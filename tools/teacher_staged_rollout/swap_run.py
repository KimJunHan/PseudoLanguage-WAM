# 수정(2026-12-02): 새 파일 — 기존 선별 도구를 '무수정'으로 개선 교사 기하·교사 미학습 장면 부분집합에 돌리는 감싸개.
#   기존 파일(p3_refiner·p3b_refiner·dump_nusc·score_nusc·field·ggs_field)은 실행 중 체인이 다시 부르는 파일이라 고치지 않고,
#   이 프로세스 안에서만 모듈 상수·기본 인자를 바꾼다(환경변수가 없으면 멈춤 — 실수로 현 교사로 도는 일 방지).
"""환경변수(필수): TGF_TEACHER_GEOM, TGF_TEACHER_CALIB(교사 기하 npz·보정 json), TGF_OUT(선별 출력 폴더)
   P3 계열 추가: ROLL_SUB_PKL(깨끗한 부분집합 pkl). L1 계열 추가: ROLL_KEEP(token 목록 json 파일 또는 token_sets.json:<키>)
명령:
  p3   <p3_refiner 인자...>      (feat/fit/base)
  p3b  <p3b_refiner 인자...>     (fit)
  l1dump <dump_nusc 인자...>     subset_indices(train, stride) 결과를 ROLL_KEEP token 으로 거름(순서 유지)
  l1score <score_nusc 인자...>   (dump 들은 이미 같은 거른 집합이어야 함 — score_nusc 의 순서 단언이 확인)
  l1filterO <src_root> <dst_root> <seeds...>  기존 O 군 덤프(교사 무관)를 ROLL_KEEP 로 걸러 복사(재현 검사용 첫 장면 유지 단언)
  evalsub --out <eval_dir>      nusc_trainsub_eval eval 을 깨끗한 부분집합 장면 목록으로(원 도구는 stride 로 장면 목록을 다시 만들어
                                devkit 'train' 분할을 175 장면으로 둠 → 예측 102 장면과 불일치 단언. 근본 수정: 장면 목록을 ROLL_SUB_PKL 에서 만든다)"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)


def need(k):
    v = os.environ.get(k)
    if not v:
        raise SystemExit(f"{k} 필요(현 교사로 잘못 도는 것 방지)")
    return v


def keep_tokens():
    s = need("ROLL_KEEP")
    if ":" in s:
        f, k = s.split(":"); return json.load(open(f))[k]
    return json.load(open(s))


def patch_geom():
    geom, calib = need("TGF_TEACHER_GEOM"), need("TGF_TEACHER_CALIB"); need("TGF_OUT")
    from tools.nusc_ggs_rerank import ggs_field as GF
    GF.GEOM, GF.CALIB = geom, calib
    GF.teacher_field.__defaults__ = (geom, calib)
    from tools.teacher_gauss_future import future_field as FF
    assert FF.GEOM == geom and FF.CALIB == calib, "future_field 가 환경변수를 안 읽음"
    from tools.teacher_splat_diff import field as FL
    FL.nusc_lines.__defaults__ = (geom, calib)
    return geom, calib


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "l1filterO":
        import torch
        keep = set(keep_tokens()); src, dst = args[0], args[1]
        for s in args[2:]:
            d = torch.load(os.path.join(src, f"O_s{s}", "dump.pt"), map_location="cpu", weights_only=False)
            S = [x for x in d["samples"] if x["token"] in keep]
            assert S[0]["idx"] == 0 == d["samples"][0]["idx"], "첫 장면이 걸러짐 — score_nusc 재현 검사 불가"
            d["samples"] = S; d["n"] = len(S); d["roll_filter"] = dict(src=src, n_keep=len(S))
            os.makedirs(os.path.join(dst, f"O_s{s}"), exist_ok=True)
            torch.save(d, os.path.join(dst, f"O_s{s}", "dump.pt"))
            print("O", s, len(S))
        return
    if cmd == "evalsub":
        import pickle  # 프로젝트 내부 info pkl(신뢰)
        sub = need("ROLL_SUB_PKL")
        from tools import nusc_trainsub_eval as NTE
        data = pickle.load(open(sub, "rb"))
        scn = {x["token"]: x["name"] for x in json.load(open(os.path.join(ROOT, "data/nuscenes", data["metadata"]["version"], "scene.json")))}
        names = []
        for x in data["infos"]:
            if not names or names[-1] != scn[x["scene_token"]]:
                names.append(scn[x["scene_token"]])
        assert len(set(names)) == len(names)
        NTE.ensure_subset = lambda stride, data_root="data/nuscenes": (sub, names)
        import argparse
        NTE.cmd_eval(argparse.Namespace(out=args[args.index("--out") + 1]))
        return
    geom, calib = patch_geom()
    print(f"[swap_run] {cmd} 교사 기하 = {geom}", flush=True)
    if cmd in ("p3", "p3b"):
        sub = need("ROLL_SUB_PKL")
        from tools.teacher_gauss_future import p3_refiner as P3
        P3.SUB_PKL = sub
        assert P3.OUT == os.environ["TGF_OUT"] or os.path.abspath(P3.OUT) == os.path.abspath(os.environ["TGF_OUT"])
        if cmd == "p3":
            a = args
            {"feat": lambda: P3.cmd_feat(a[1], a[2], a[3]), "fit": lambda: P3.cmd_fit(a[1], a[2], a[3], int(a[4])),
             "base": lambda: P3.cmd_base(a[1], a[2])}[a[0]]()
        else:
            from tools.teacher_gauss_future import p3b_refiner as P3B
            assert args[0] == "fit"
            P3B.cmd_fit(args[1], args[2], args[3], int(args[4]))
    elif cmd == "l1dump":
        keep = set(keep_tokens())
        from tools.teacher_splat_diff import dump_nusc as DN
        orig = DN.subset_indices

        def sub_idx(infos, stride):
            idx = [i for i in orig(infos, stride) if infos[i]["token"] in keep]
            assert idx and idx[0] == 0, "첫 장면(train 색인 0)이 걸러짐"
            return idx
        DN.subset_indices = sub_idx
        sys.argv = ["dump_nusc.py"] + args
        DN.main()
    elif cmd == "l1score":
        from tools.teacher_splat_diff import score_nusc as SN
        sys.argv = ["score_nusc.py"] + args
        SN.main()
    else:
        raise SystemExit(cmd)


if __name__ == "__main__":
    main()
