// 수정(2026-11-11): 평가 전용 결정적 순전파 커널. 원본 ops/src/deformable_aggregation_cuda.cu 의
//   deformable_aggregation_kernel 은 (bs, anchor, pts, cam, scale, c) 마다 한 스레드가 atomicAdd 로 출력에 더해
//   합산 순서가 실행마다 달라진다. 여기서는 출력 원소 (bs, anchor, c) 마다 한 스레드가 pts → cams → scales 고정 순서로
//   fp32 레지스터에 더하고 한 번 저장한다(원자 연산 없음 → 같은 입력이면 비트 단위로 같은 출력).
//   bilinear 표본추출·경계 마스크·가중치/위치 색인·h_im/w_im 계산식은 원본과 글자 그대로 같게 두었다.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>


// 원본 bilinear_sampling 과 같은 코드(이름만 다름).
__device__ float bilinear_sampling_det(
    const float *&bottom_data, const int &height, const int &width,
    const int &num_embeds, const float &h_im, const float &w_im,
    const int &base_ptr
) {
  const int h_low = floorf(h_im);
  const int w_low = floorf(w_im);
  const int h_high = h_low + 1;
  const int w_high = w_low + 1;

  const float lh = h_im - h_low;
  const float lw = w_im - w_low;
  const float hh = 1 - lh, hw = 1 - lw;

  const int w_stride = num_embeds;
  const int h_stride = width * w_stride;
  const int h_low_ptr_offset = h_low * h_stride;
  const int h_high_ptr_offset = h_low_ptr_offset + h_stride;
  const int w_low_ptr_offset = w_low * w_stride;
  const int w_high_ptr_offset = w_low_ptr_offset + w_stride;

  float v1 = 0;
  if (h_low >= 0 && w_low >= 0) {
    const int ptr1 = h_low_ptr_offset + w_low_ptr_offset + base_ptr;
    v1 = bottom_data[ptr1];
  }
  float v2 = 0;
  if (h_low >= 0 && w_high <= width - 1) {
    const int ptr2 = h_low_ptr_offset + w_high_ptr_offset + base_ptr;
    v2 = bottom_data[ptr2];
  }
  float v3 = 0;
  if (h_high <= height - 1 && w_low >= 0) {
    const int ptr3 = h_high_ptr_offset + w_low_ptr_offset + base_ptr;
    v3 = bottom_data[ptr3];
  }
  float v4 = 0;
  if (h_high <= height - 1 && w_high <= width - 1) {
    const int ptr4 = h_high_ptr_offset + w_high_ptr_offset + base_ptr;
    v4 = bottom_data[ptr4];
  }

  const float w1 = hh * hw, w2 = hh * lw, w3 = lh * hw, w4 = lh * lw;

  const float val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);
  return val;
}


// 수정(2026-11-11): 스레드 = 출력 원소 (batch, anchor, channel). 이웃 스레드가 이웃 channel 을 읽어 특징 읽기는 원본처럼 연속이다.
__global__ void deformable_aggregation_det_kernel(
    const long long num_kernels,  // = batch_size * num_anchors * num_embeds
    float* output,
    const float* mc_ms_feat,
    const int* spatial_shape,
    const int* scale_start_index,
    const float* sample_location,
    const float* weights,
    int batch_size,
    int num_cams,
    int num_feat,
    int num_embeds,
    int num_scale,
    int num_anchors,
    int num_pts,
    int num_groups
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_kernels) return;

    const long long out_index = idx;
    const int channel_index = idx % num_embeds;
    idx /= num_embeds;
    int anchor_index = idx % num_anchors;
    idx /= num_anchors;
    const int batch_index = idx % batch_size;

    anchor_index = batch_index * num_anchors + anchor_index;  // 원본과 같이 (batch, anchor) 를 합친 색인
    const int group_index = channel_index / (num_embeds / num_groups);

    float acc = 0.0f;
    for (int pts_index = 0; pts_index < num_pts; ++pts_index) {
        for (int cam_index = 0; cam_index < num_cams; ++cam_index) {
            const int loc_offset = ((anchor_index * num_pts + pts_index) * num_cams + cam_index) << 1;
            // 원본과 같은 경계 조건(그 (pts, cam) 의 모든 scale 항을 건너뜀; NaN 은 원본처럼 통과)
            const float loc_w = sample_location[loc_offset];
            if (loc_w <= 0 || loc_w >= 1) continue;
            const float loc_h = sample_location[loc_offset + 1];
            if (loc_h <= 0 || loc_h >= 1) continue;
            // weights: bs, anchor, pts, cam, scale, group — 원본의 idx / (num_embeds / num_groups) 와 같은 원소
            const long long w_base = ((long long)(anchor_index * num_pts + pts_index) * num_cams + cam_index) * num_scale;
            for (int scale_index = 0; scale_index < num_scale; ++scale_index) {
                const float weight = weights[(w_base + scale_index) * num_groups + group_index];
                int cam_scale_index = cam_index * num_scale + scale_index;
                const int value_offset = (batch_index * num_feat + scale_start_index[cam_scale_index]) * num_embeds + channel_index;

                cam_scale_index = cam_scale_index << 1;
                const int h = spatial_shape[cam_scale_index];
                const int w = spatial_shape[cam_scale_index + 1];

                const float h_im = loc_h * h - 0.5;  // 원본과 같은 식(double 상수 포함)
                const float w_im = loc_w * w - 0.5;

                // 원본은 (표본 × weight) 를 따로 반올림한 뒤 atomicAdd 한다. 같은 항이 되도록 곱·합을 FMA 로 합치지 않는다.
                const float term = __fmul_rn(
                    bilinear_sampling_det(mc_ms_feat, h, w, num_embeds, h_im, w_im, value_offset), weight);
                acc = __fadd_rn(acc, term);
            }
        }
    }
    output[out_index] = acc;  // 원자 연산 없이 한 번 저장
}


void deformable_aggregation_det(
    float* output,
    const float* mc_ms_feat,
    const int* spatial_shape,
    const int* scale_start_index,
    const float* sample_location,
    const float* weights,
    int batch_size,
    int num_cams,
    int num_feat,
    int num_embeds,
    int num_scale,
    int num_anchors,
    int num_pts,
    int num_groups
) {
    const long long num_kernels = (long long)batch_size * num_anchors * num_embeds;
    if (num_kernels == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();  // 원본(2026-11-05 수정)과 같이 현재 스트림
    const int threads = 128;
    const long long blocks = (num_kernels + threads - 1) / threads;
    deformable_aggregation_det_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
        num_kernels, output,
        mc_ms_feat, spatial_shape, scale_start_index, sample_location, weights,
        batch_size, num_cams, num_feat, num_embeds, num_scale, num_anchors, num_pts, num_groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
