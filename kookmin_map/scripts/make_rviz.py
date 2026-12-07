"""Autoware 기본 autoware.rviz 를 바탕으로 HiP-AD 시각화용 rviz 설정을 만든다.

- RecognitionResultOnImage 패널(좌측 카메라 영상): 신호등 디버그 영상 대신 /hipad/debug/image
  (전방 카메라 + HiP-AD 3D 박스·벡터맵·계획 투영)
- 3D 뷰에 "HiP-AD" 그룹 추가: 벡터맵(/hipad/debug/map), 계획 경로(/hipad/debug/plan, DRIVE 모드),
  6대 카메라 모자이크 영상 패널 "HiP-AD 6 cams"(/hipad/debug/image_6cam: 앞좌·앞·앞우 / 뒤좌·뒤·뒤우, HiP-AD 박스 투영)
- 객체(/perception/object_recognition/objects), 지도, LiDAR, 차량 상태 패널 등은 autoware.rviz 그대로

Autoware 버전이 바뀌어도 맞도록 실행 시점에 설치된 autoware.rviz 에서 생성한다 (run_autoware.sh 가 호출).
  python scripts/make_rviz.py [src.rviz] [out.rviz]
"""
import copy
import os
import sys

import yaml

SRC = "/opt/autoware/share/autoware_launch/rviz/autoware.rviz"


def _topic(value):
    return {"Depth": 5, "Durability Policy": "Volatile", "History Policy": "Keep Last",
            "Reliability Policy": "Reliable", "Value": value}


def _walk(displays):
    for d in displays:
        yield d
        yield from _walk(d.get("Displays", []) or [])


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else SRC
    dst = sys.argv[2] if len(sys.argv) > 2 else "/tmp/hipad_autoware.rviz"
    with open(src) as f:
        cfg = yaml.safe_load(f)
    vm = cfg["Visualization Manager"]

    n = 0
    for d in _walk(vm["Displays"]):
        if d.get("Name") == "RecognitionResultOnImage":
            d["Topic"] = _topic("/hipad/debug/image")
            d["Enabled"] = True
            n += 1
    if n == 0:
        raise SystemExit("autoware.rviz 에 RecognitionResultOnImage 디스플레이가 없음")

    vm["Displays"].append({
        "Class": "rviz_common/Group", "Enabled": True, "Name": "HiP-AD",
        "Displays": [
            {"Class": "rviz_default_plugins/MarkerArray", "Enabled": True, "Name": "HiP-AD vector map",
             "Namespaces": {}, "Topic": _topic("/hipad/debug/map"), "Value": True},
            {"Class": "rviz_default_plugins/MarkerArray", "Enabled": True, "Name": "HiP-AD plan",
             "Namespaces": {}, "Topic": _topic("/hipad/debug/plan"), "Value": True},
            {"Class": "rviz_default_plugins/Marker", "Enabled": True, "Name": "Area (campus/parking)",
             "Namespaces": {}, "Topic": _topic("/sv/area_marker"), "Value": True},
            {"Class": "rviz_default_plugins/Image", "Enabled": True, "Name": "HiP-AD 6 cams",
             "Max Value": 1, "Median window": 5, "Min Value": 0, "Normalize Range": False,
             "Topic": _topic("/hipad/debug/image_6cam"), "Value": True},
        ],
    })
    # 6대 카메라 모자이크 패널: 하단에 넓게 도킹
    wg = cfg.setdefault("Window Geometry", {})
    wg["HiP-AD 6 cams"] = {"collapsed": False}
    # 시작 시점: 지도 전체 대신 ego 를 뒤·위에서 따라가는 3인칭 뷰(base_link 추종). 기본 autoware.rviz 는
    # "viewer" 프레임 기준 TopDownOrtho 라 시작 시 지도 원점 쪽이 보였다. 저장 뷰의 TopDownOrtho 도 base_link 추종으로.
    views = vm["Views"]
    follower = next((v for v in views.get("Saved", []) if v.get("Class", "").endswith("ThirdPersonFollower")), None)
    if follower is not None:
        cur = dict(copy.deepcopy(follower), Name="Current View", Value="ThirdPersonFollower (rviz_default_plugins)",
                   Distance=35.0, Pitch=0.75, Yaw=3.141592, **{"Target Frame": "base_link"})
        if os.environ.get("SV_RVIZ_VIEW") == "1":     # ros/sv_rviz_view 플러그인: /sv/rviz_view 로 거리·피치 변경 (view_director.py)
            cur.update(Class="sv_rviz_view/DirectedFollower", Value="DirectedFollower (sv_rviz_view)")
        views["Current"] = cur
    for v in views.get("Saved", []):
        if v.get("Target Frame") == "viewer":
            v["Target Frame"] = "base_link"

    with open(dst, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True, width=1 << 20)
    print(dst)


if __name__ == "__main__":
    main()
