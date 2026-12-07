"""RGB 의미분할: bag 의 6 카메라 JPEG 을 지상 구간에서 hz 로 샘플해 분할 모델을 돌리고 클래스 id PNG(1/2 해상도)를 저장.
  CUDA_VISIBLE_DEVICES=1 /opt/hipad-venv/bin/python seg_images.py BAG_DIR OUT_DIR [--model mapillary|cityscapes] [--hz 2] [--levels levels.json --level surface|underground]
                                                   [--sample N (카메라당 N 장만 + 컬러 미리보기)] [--cams cam0,cam1,...] [--t0 --t1 (bag 상대 초)]
출력: OUT_DIR/camN/<stamp_ns>.png (uint8 클래스 id, 640x360), OUT_DIR/seg_meta.json (id2label, road/nonroad/ignore 그룹, 노출 보정 ms), preview/*.jpg
  mapillary  = facebook/mask2former-swin-large-mapillary-vistas-semantic (65 클래스, 야간·우천 포함 학습; 느림 ~4 fps)
  cityscapes = nvidia/segformer-b2-finetuned-cityscapes-1024-1024 (19 클래스; 빠름 ~40 fps, 주간 데이터만)"""
import sys, os, glob, json, argparse, time, numpy as np, cv2, torch, yaml
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
ap = argparse.ArgumentParser(); ap.add_argument("bag"); ap.add_argument("out"); ap.add_argument("--model", default="mapillary"); ap.add_argument("--hz", type=float, default=2.0)
ap.add_argument("--levels"); ap.add_argument("--level", default="surface", choices=["surface", "underground"], help="levels.json 기준 지상만/지하만"); ap.add_argument("--sample", type=int, default=0); ap.add_argument("--cams", default="cam0,cam1,cam2,cam3,cam4,cam5"); ap.add_argument("--t0", type=float); ap.add_argument("--t1", type=float)
ap.add_argument("--calib", default="/workspace/sv/sonata/sonata_6cam_calib.yaml"); ap.add_argument("--batch", type=int, default=4)
a = ap.parse_args(); cams = a.cams.split(","); os.makedirs(a.out, exist_ok=True); [os.makedirs(f"{a.out}/{c}", exist_ok=True) for c in cams]; os.makedirs(f"{a.out}/preview", exist_ok=True)
dev = "cuda"
if a.model == "cityscapes":
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    name = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"; proc = SegformerImageProcessor.from_pretrained(name); model = SegformerForSemanticSegmentation.from_pretrained(name).to(dev).eval().half()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    road = {"road"}; nonroad = {"sidewalk", "building", "wall", "fence", "vegetation", "terrain"}
    def infer(imgs):  # BGR 리스트 → (N,h,w) 클래스 id (입력 1/4 해상도 로짓을 1/2 로)
        x = proc(images=[im[:, :, ::-1] for im in imgs], return_tensors="pt", do_resize=False)["pixel_values"].to(dev).half()
        with torch.no_grad(): lg = model(pixel_values=x).logits
        lg = torch.nn.functional.interpolate(lg.float(), size=(imgs[0].shape[0] // 2, imgs[0].shape[1] // 2), mode="bilinear", align_corners=False)
        return lg.argmax(1).byte().cpu().numpy()
else:
    from transformers import Mask2FormerForUniversalSegmentation, AutoImageProcessor
    name = "facebook/mask2former-swin-large-mapillary-vistas-semantic"; proc = AutoImageProcessor.from_pretrained(name); model = Mask2FormerForUniversalSegmentation.from_pretrained(name).to(dev).eval().half()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    road = {"Road", "Lane Marking - General", "Lane Marking - Crosswalk", "Crosswalk - Plain", "Manhole", "Service Lane", "Parking", "Catch Basin", "Pothole"}
    nonroad = {"Sidewalk", "Curb", "Curb Cut", "Pedestrian Area", "Bike Lane", "Rail Track", "Terrain", "Vegetation", "Building", "Wall", "Fence", "Guard Rail", "Barrier", "Water", "Sand", "Snow", "Mountain", "Bridge", "Tunnel", "Other Barrier"}
    def infer(imgs):
        inp = proc(images=[im[:, :, ::-1] for im in imgs], return_tensors="pt"); inp = {k: (v.to(dev).half() if v.dtype == torch.float32 else v.to(dev)) for k, v in inp.items()}
        with torch.no_grad(): out = model(**inp)
        h, w = imgs[0].shape[0] // 2, imgs[0].shape[1] // 2
        segs = proc.post_process_semantic_segmentation(out, target_sizes=[(h, w)] * len(imgs))
        return np.stack([s.byte().cpu().numpy() for s in segs])
lab2id = {v: k for k, v in id2label.items()}
missing = [n for n in road | nonroad if n not in lab2id]; print("라벨 없음:", missing) if missing else None
road_ids = sorted(lab2id[n] for n in road if n in lab2id); nonroad_ids = sorted(lab2id[n] for n in nonroad if n in lab2id)
cal = yaml.safe_load(open(a.calib))["cameras"]; expo = {c: float(cal[c].get("stamp_minus_exposure_ms", 0)) for c in cams}
json.dump(dict(model=name, id2label=id2label, road_ids=road_ids, nonroad_ids=nonroad_ids, exposure_ms=expo, scale=0.5), open(f"{a.out}/seg_meta.json", "w"), indent=1, ensure_ascii=False)
ug = []
if a.levels: ug = json.load(open(a.levels))["underground"]
rng = np.random.RandomState(0); palette = rng.randint(0, 255, (256, 3)).astype(np.uint8); palette[road_ids] = (0, 200, 0)
files = sorted(glob.glob(f"{a.bag}/*.mcap"), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
last = {c: -1e9 for c in cams}; n_done = {c: 0 for c in cams}; buf = []; t_start = None; t_begin = time.time()
def flush():
    global buf
    if not buf: return
    segs = infer([b[2] for b in buf])
    for (c, st, im), sg in zip(buf, segs):
        cv2.imwrite(f"{a.out}/{c}/{st}.png", sg)
        if a.sample: cv2.imwrite(f"{a.out}/preview/{c}_{st}.jpg", np.hstack([cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2)), cv2.addWeighted(cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2)), 0.4, palette[sg][:, :, ::-1], 0.6, 0)]))
    buf = []
topics = [f"/{c}/image_raw/compressed" for c in cams]
for f in files:
    if a.sample and all(n_done[c] >= a.sample for c in cams): break
    with open(f, "rb") as fh:
        for sch, ch, msg, m in make_reader(fh, decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=topics):
            c = ch.topic.split("/")[1]; st = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec; t = st * 1e-9
            if t_start is None: t_start = t
            if a.t0 is not None and t - t_start < a.t0: continue
            if a.t1 is not None and t - t_start > a.t1: continue
            if a.sample and n_done[c] >= a.sample: continue
            if t - last[c] < 1.0 / a.hz - 1e-3: continue
            if ug and (any(u0 <= t <= u1 for u0, u1 in ug) != (a.level == "underground")): continue
            last[c] = t; n_done[c] += 1
            im = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR)
            if im is None: continue
            buf.append((c, st, im))
            if len(buf) >= a.batch: flush()
    flush(); print(os.path.basename(f), {c: n_done[c] for c in cams}, f"{time.time() - t_begin:.0f}s", flush=True)
flush(); print("done", n_done)
