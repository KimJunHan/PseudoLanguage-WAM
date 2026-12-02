// 수정(2026-11-11): 평가 전용 결정적 순전파 — 원본 deformable_aggregation.cpp 의 forward 와 같은 인자·모양·반환(float32 [bs, anchor, c]).
//   원본은 atomicAdd 로 pts×cams×scales 항을 더해 합산 순서가 실행마다 달라진다(≈5e-7). 여기서는 출력 원소마다 한 스레드가
//   pts → cams → scales 고정 순서로 레지스터에 더한 뒤 한 번 저장한다. 역전파는 제공하지 않는다(원본 확장의 backward 를 그대로 쓴다).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void deformable_aggregation_det(
  float* output, const float* mc_ms_feat, const int* spatial_shape, const int* scale_start_index,
  const float* sample_location, const float* weights,
  int batch_size, int num_cams, int num_feat, int num_embeds, int num_scale,
  int num_anchors, int num_pts, int num_groups);

/* feat: bs, num_feat, c */
/* _spatial_shape: cam, scale, 2 */
/* _scale_start_index: cam, scale */
/* _sampling_location: bs, anchor, pts, cam, 2 */
/* _weights: bs, anchor, pts, cam, scale, group */
/* output: bs, anchor, c */
at::Tensor deformable_aggregation_det_forward(
  const at::Tensor &_mc_ms_feat,
  const at::Tensor &_spatial_shape,
  const at::Tensor &_scale_start_index,
  const at::Tensor &_sampling_location,
  const at::Tensor &_weights
) {
  // 수정(2026-11-11): 원본은 검사 없이 data_ptr 를 썼다. 모양·형식이 어긋나면 조용히 틀리지 않도록 확인만 추가(값 계산과 무관).
  TORCH_CHECK(_mc_ms_feat.is_cuda() && _mc_ms_feat.scalar_type() == at::kFloat && _mc_ms_feat.is_contiguous(), "mc_ms_feat: contiguous float32 CUDA");
  TORCH_CHECK(_sampling_location.scalar_type() == at::kFloat && _sampling_location.is_contiguous(), "sampling_location: contiguous float32");
  TORCH_CHECK(_weights.scalar_type() == at::kFloat && _weights.is_contiguous(), "weights: contiguous float32");
  TORCH_CHECK(_spatial_shape.scalar_type() == at::kInt && _spatial_shape.is_contiguous(), "spatial_shape: contiguous int32");
  TORCH_CHECK(_scale_start_index.scalar_type() == at::kInt && _scale_start_index.is_contiguous(), "scale_start_index: contiguous int32");
  TORCH_CHECK(_mc_ms_feat.dim() == 3 && _sampling_location.dim() == 5 && _weights.dim() == 6 && _spatial_shape.dim() == 3, "rank mismatch");
  at::DeviceGuard guard(_mc_ms_feat.device());
  const at::cuda::OptionalCUDAGuard device_guard(device_of(_mc_ms_feat));
  int batch_size = _mc_ms_feat.size(0);
  int num_feat = _mc_ms_feat.size(1);
  int num_embeds = _mc_ms_feat.size(2);
  int num_cams = _spatial_shape.size(0);
  int num_scale = _spatial_shape.size(1);
  int num_anchors = _sampling_location.size(1);
  int num_pts = _sampling_location.size(2);
  int num_groups = _weights.size(5);
  TORCH_CHECK(_sampling_location.size(0) == batch_size && _sampling_location.size(3) == num_cams && _sampling_location.size(4) == 2, "sampling_location shape");
  TORCH_CHECK(_weights.size(0) == batch_size && _weights.size(1) == num_anchors && _weights.size(2) == num_pts &&
              _weights.size(3) == num_cams && _weights.size(4) == num_scale, "weights shape");
  TORCH_CHECK(num_groups > 0 && num_embeds % num_groups == 0, "num_embeds % num_groups");

  // 원본과 같이 0 으로 초기화(유효 항이 없는 출력은 0). 커널이 모든 원소를 저장하므로 empty 로도 되지만 원본과 맞춘다.
  auto output = at::zeros({batch_size, num_anchors, num_embeds}, _mc_ms_feat.options());
  deformable_aggregation_det(
    output.data_ptr<float>(),
    _mc_ms_feat.data_ptr<float>(), _spatial_shape.data_ptr<int>(), _scale_start_index.data_ptr<int>(),
    _sampling_location.data_ptr<float>(), _weights.data_ptr<float>(),
    batch_size, num_cams, num_feat, num_embeds, num_scale, num_anchors, num_pts, num_groups);
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("deformable_aggregation_det_forward", &deformable_aggregation_det_forward,
        "deterministic (fixed-order, no atomics) deformable_aggregation forward");
}
