"""BEV extent json 과 같은 범위·해상도로 정사영상을 잘라 PNG 로 (호스트 gdal_translate).  python ortho_crop.py bev.png.json ortho.tif out.png"""
import sys, json, subprocess
e = json.load(open(sys.argv[1]))
subprocess.run(["gdal_translate", "-q", "-of", "PNG", "-projwin", str(e["x0"]), str(e["y1"]), str(e["x1"]), str(e["y0"]), "-outsize", str(e["W"]), str(e["H"]), sys.argv[2], sys.argv[3]], check=True)
