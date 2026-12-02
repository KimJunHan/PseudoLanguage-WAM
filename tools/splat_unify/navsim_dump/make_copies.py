# 신규(2026-12-02): splat 통일 NAVSIM 재덤프 — 기존 덤프 도구 3 개(tools/navsim/epdms92/{dump_eval_features_agent,dump_chain_windows_agent,dump_eval_split_agent}.py)의
#   사본을 만든다(원본 무수정). 바뀐 것: rescore 감싸개에서 같은 입력으로 공유 splat 점유 P(models/common/splat_rescore_shared.py, σ_v 0)를 계산해
#   splatP16 키로 기록. box 추론·선택·기존 키·기준 비트 단언은 그대로(→ 기존 덤프·배포 예측과 비트 동일해야 통과).
#   splat config(SparsePlanDecoderSplatUnified)는 같은 텐서로 같은 함수를 부르므로 resc_splat = logsigmoid(raw16) + λ log(1 − splatP16) 가 splat 추론과 같다.
import os, re
SRC = "/home1/irteam/data-vol1/src/HiP-AD_refactor/tools/navsim/epdms92"
DST = os.path.dirname(os.path.abspath(__file__))
HOOK = '''        cap["resc"] = r[0].detach().float().cpu().numpy().copy()
        cap["splatP"] = _splatP(pdec, *args)   # 수정(2026-12-02): splat 통일 — 같은 입력의 공유 splat 점유'''
FUNC = '''

def _splatP(pdec, plan_reg, motion_cls, motion_reg, det_anchors, det_confidence, *rest):   # 수정(2026-12-02): splat 통일
    import importlib
    b = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) else "projects.mmdet3d_plugin"
    sh = importlib.import_module(b + ".models.common.splat_rescore_shared")
    with torch.no_grad():
        Pm, _ = sh.splat_occupancy(plan_reg, motion_cls, motion_reg, det_anchors, det_confidence, ego_size=pdec.ego_size,
                                   ego_start_yaw=pdec.ego_start_yaw, ego_offset=pdec.rescore_ego_offset, dt=0.5,
                                   sigma_v=sh.SHARED["sigma_v"])
    return Pm.detach().float().cpu().numpy().copy()
'''


def sub1(s, a, b):
    n = s.count(a)
    if n != 1:
        raise SystemExit(f"치환 대상 {n} 개: {a[:60]}")
    return s.replace(a, b)


def patch(name, out, extra=()):
    s = open(os.path.join(SRC, name)).read()
    s = "# 수정(2026-12-02): splat 통일 사본(tools/splat_unify/navsim_dump/make_copies.py 로 생성) — splatP16 기록 추가. 원본: tools/navsim/epdms92/" + name + "\n" + s
    for a, b in extra:
        s = sub1(s, a, b)
    s = sub1(s, '        cap["resc"] = r[0].detach().float().cpu().numpy().copy()', HOOK)
    s = sub1(s, 'rec["raw16"].append(raw); rec["resc16"].append(resc); rec["sel"].append(sel)',
             'rec["raw16"].append(raw); rec["resc16"].append(resc); rec["sel"].append(sel); rec["splatP16"].append(cap["splatP"][0])   # 수정(2026-12-02)')
    s = re.sub(r'(\n\s*rec = \{k: \[\] for k in \("tokens",)', r'\1 "splatP16",', s, count=1)
    assert '"splatP16",' in s
    s = sub1(s, "\ndef main():", FUNC + "\n\ndef main():")
    open(os.path.join(DST, out), "w").write(s)


patch("dump_eval_features_agent.py", "dump_eval_features_agent_splatp.py",
      [("HERE = Path(osp.abspath(__file__)).parent", f'HERE = Path("{SRC}")   # 수정(2026-12-02): 사본 — 원본 폴더 기준')])
patch("dump_eval_split_agent.py", "dump_eval_split_agent_splatp.py")
s = open(os.path.join(SRC, "dump_chain_windows_agent.py")).read()
s = "# 수정(2026-12-02): splat 통일 사본 — DF 만 splatP16 기록판으로. 원본: tools/navsim/epdms92/dump_chain_windows_agent.py\n" + s
s = sub1(s, "HERE = Path(osp.abspath(__file__)).parent", f'HERE = Path("{SRC}")   # 수정(2026-12-02)')
s = sub1(s, "sys.path.insert(0, str(HERE))\n", f'sys.path.insert(0, str(HERE))\nsys.path.insert(0, "{DST}")   # 수정(2026-12-02)\n')
s = sub1(s, "import dump_eval_features_agent as DF", "import dump_eval_features_agent_splatp as DF")
open(os.path.join(DST, "dump_chain_windows_agent_splatp.py"), "w").write(s)
print("ok")
