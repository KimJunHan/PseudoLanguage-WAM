"""라벨 점군(LAS, classification) → BEV PNG (지면 회색, 노면표시 노랑, 연석 파랑, 객체 빨강) + extent json (5186).
  sonata/slam/.venv/bin/python render_bev.py labeled.las out.png [cell=0.10]"""
import sys, json, numpy as np, laspy, cv2
las = laspy.read(sys.argv[1]); out = sys.argv[2]; cell = float(sys.argv[3]) if len(sys.argv) > 3 else 0.10
x, y, c = np.asarray(las.x), np.asarray(las.y), np.asarray(las.classification)
x0, y0, x1, y1 = x.min(), y.min(), x.max(), y.max(); W, H = int((x1 - x0) / cell) + 1, int((y1 - y0) / cell) + 1
img = np.zeros((H, W, 3), np.uint8); col = {1: (90, 90, 90), 3: (200, 120, 40), 4: (40, 40, 220), 5: (40, 120, 40), 2: (40, 220, 250)}
for k in (5, 4, 3, 1, 2):     # 뒤에 그리는 클래스가 위에 보임
    m = c == k; ix = ((x[m] - x0) / cell).astype(int); iy = (H - 1 - (y[m] - y0) / cell).astype(int); img[iy, ix] = col[k]
cv2.imwrite(out, img); json.dump(dict(x0=float(x0), y0=float(y0), x1=float(x1), y1=float(y1), cell=cell, W=W, H=H), open(out + ".json", "w"))
print(out, W, H, "extent", x0, y0, x1, y1)
