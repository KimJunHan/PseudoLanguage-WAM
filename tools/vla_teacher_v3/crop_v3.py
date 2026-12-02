# 수정(2026-12-01): 교사 재생성 v3 — 먼 거리 질문(Q2)의 '먼 거리 띠' 잘라내기. 설계 docs/teacher_regen_v3_20261201.md §2.3.
"""카메라별 먼 거리 띠(가로 전체 폭 × 지평선 근처 행 범위) — 고정 기하 규칙.

규칙(추론 때도 같은 값 — GT·학생 출력·교사 출력 어느 것도 쓰지 않는다. 입력은 카메라 내부·외부 보정값뿐):
  자차(ego) 좌표에서 지면 z = 0. 카메라마다 영상 열 u 를 33 개 고르고 그 열의 시선 방향(수평 성분)으로
  카메라에서 수평 거리 d ∈ {D_NEAR, D_FAR} 떨어진 점을 높이 z ∈ {0, H_TOP} 로 만든다 → 영상에 투영한 행 v 의
  최솟값 − MARGIN ~ 최댓값 + MARGIN 을 띠로 한다(영상 안으로 자름, 짝수 행).
  D_NEAR = FAR_MIN − 3 m (물체 중심이 20 m 여도 가까운 면·바닥 접점은 더 가깝다), D_FAR = 60 m, H_TOP = 4.0 m(버스·트럭 높이).
  보정값은 차량(로그)마다 거의 같아 띠가 표본마다 거의 일정하다 → 교사가 행 범위↔거리 관계를 배울 수 있다.
  프롬프트에 현재 프레임 띠 행 범위를 고정폭으로 적는다(common_v3.crop_rows_line).
해상도: 잘라낸 띠를 v2 와 같은 화소 예산(min = max = 200·28·28)으로 Qwen 처리기에 넣는다 → 영상 토큰 수는 장당 ≈ 180 으로 v2 와 같고,
  띠가 원본의 ≈ 1/3 높이라 축척이 ≈ 2 배(effective_scale 로 계산해 기록).
"""
import numpy as np

D_NEAR_MARGIN = 3.0
D_FAR = 60.0
H_TOP = 4.0
MARGIN_PX = 8
N_COLS = 33
IMG_W, IMG_H = 1600, 900                         # nuScenes 카메라 원본(check_images 가 실제 파일로 확인)
PIXELS = 200 * 28 * 28                           # sft_common.PIXELS 와 같은 값(v2 교사 화소 예산)
QWEN_CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")


def quat_to_R(q):
    w, x, y, z = [float(v) for v in q]
    n = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def band_rows(cam, far_min=20.0, w=IMG_W, h=IMG_H):
    """cam = info['cams'][name] (cam_intrinsic, sensor2ego_rotation/translation). 반환 (top, bottom) 원본 행(포함·배타 [top, bottom))."""
    K = np.asarray(cam["cam_intrinsic"], np.float64)
    R = quat_to_R(cam["sensor2ego_rotation"]); t = np.asarray(cam["sensor2ego_translation"], np.float64)
    Kinv = np.linalg.inv(K)
    vs = []
    for u in np.linspace(0, w - 1, N_COLS):
        d_cam = Kinv @ np.array([u, K[1, 2], 1.0])
        d_ego = R @ d_cam
        hz = d_ego[:2] / max(np.linalg.norm(d_ego[:2]), 1e-9)
        for d in (far_min - D_NEAR_MARGIN, D_FAR):
            for z in (0.0, H_TOP):
                P = np.array([t[0] + d * hz[0], t[1] + d * hz[1], z])
                pc = R.T @ (P - t)
                if pc[2] <= 0.1:
                    continue
                vs.append(float((K @ pc)[1] / pc[2]))
    if not vs:
        raise ValueError("띠 계산 실패(투영 점 없음) — 보정값 확인")
    top = int(max(0, np.floor(min(vs)) - MARGIN_PX)); bot = int(min(h, np.ceil(max(vs)) + MARGIN_PX))
    top -= top % 2; bot += bot % 2
    return top, min(bot, h)


def sample_bands(info, far_min=20.0):
    """6 캠(Qwen 순서) 띠 [(top, bottom)]."""
    return [band_rows(info["cams"][c], far_min) for c in QWEN_CAMS]


def smart_resize(height, width, factor=28, min_pixels=PIXELS, max_pixels=PIXELS):
    """transformers Qwen2-VL 처리기와 같은 식(transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize).
    test_v3_cpu 가 설치된 transformers 함수와 값이 같은지 대조한다."""
    import math
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def effective_scale(top, bot, w=IMG_W):
    """띠 (bot−top)×w(조각이면 조각 폭) 를 처리기에 넣었을 때 원본 대비 축척과 영상 토큰 수(2×2 병합 뒤)."""
    hh, ww = smart_resize(bot - top, w)
    return ww / w, (hh // 28) * (ww // 28)


def base_scale(w=IMG_W, h=IMG_H):
    hh, ww = smart_resize(h, w)
    return ww / w, (hh // 28) * (ww // 28)


TILE_OVERLAP = 64                                # px, 띠를 가로로 n 조각 낼 때 이웃 조각 겹침(경계에 걸친 물체 보존)


def tile_cols(n, w=IMG_W, overlap=TILE_OVERLAP):
    """띠를 가로 n 조각 → [(left, right)]. n=1 이면 전체 폭. 조각 폭 = (w + (n−1)·overlap) / n (짝수 반올림)."""
    if n == 1:
        return [(0, w)]
    tw = int(np.ceil((w + (n - 1) * overlap) / n)); tw += tw % 2
    out = []
    for k in range(n):
        l = min(k * (tw - overlap), w - tw)
        out.append((l, l + tw))
    return out


def crop_boxes(bands, n_tiles):
    """[(top, bottom)]*6 → 캠·조각 순서의 (left, top, right, bottom) 목록(캠 바깥 고리, 조각 안쪽 고리)."""
    return [(l, t, r, b) for (t, b) in bands for (l, r) in tile_cols(n_tiles)]


def crop_image(img, box):
    """PIL 영상 → 잘라낸 조각. 크기가 보정 가정(1600×900)과 다르면 실패(조용한 대체 금지)."""
    if img.size != (IMG_W, IMG_H):
        raise ValueError(f"영상 크기 {img.size} != {(IMG_W, IMG_H)}")
    return img.crop(tuple(int(v) for v in box))


# ---------------------------------------------------------------- 검사용(라벨 쪽 — 추론에 쓰지 않음)
def box_corners_lidar(b):
    """gt_box (x,y,z,l,w,h,yaw) lidar 프레임(z = 박스 바닥 또는 중심 — infos 규약은 test 에서 무관: 높이 범위로 쓴다)."""
    x, y, z, l, w, h, yaw = [float(v) for v in b[:7]]
    c, s = np.cos(yaw), np.sin(yaw)
    pts = []
    for a in (l / 2, -l / 2):
        for bb in (w / 2, -w / 2):
            for zz in (z - h / 2, z + h / 2):
                pts.append([x + c * a - s * bb, y + s * a + c * bb, zz])
    return np.asarray(pts)


def project_box(cam, corners_lidar):
    """lidar 꼭짓점 → (u0, v0, u1, v1, depth_center) 또는 None(카메라 뒤). sensor2lidar: p_l = R p_c + t."""
    R = np.asarray(cam["sensor2lidar_rotation"], np.float64); t = np.asarray(cam["sensor2lidar_translation"], np.float64)
    K = np.asarray(cam["cam_intrinsic"], np.float64)
    pc = (corners_lidar - t) @ R                         # = R^T (p − t)
    if (pc[:, 2] <= 0.1).any():
        return None
    uv = (pc @ K.T)[:, :2] / pc[:, 2:3]
    return float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max()), float(pc[:, 2].mean())
