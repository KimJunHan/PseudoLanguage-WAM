# 수정(2026-11-16): 안전·승차감 가중 보상 시험(hipad_bw env, CPU) — 신규 파일. load_grpo 가 기존 config 24 개에서 수정 전과 같은 dict 를
#   내는지, 새 config 가 reward_weights 하나만 다른지, 잘못된 가중을 거부하는지, prev_token_map 규칙을 본다.
#   사용: source /home1/irteam/data-vol1/hipad_env.sh && CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/navsim/grpo/tests/test_safe_reward_cfg_20261116.py
import sys, importlib.machinery, importlib.util, os, tempfile
sys.path.insert(0, "tools/navsim/grpo")
import train_loop as NEW
ld = importlib.machinery.SourceFileLoader("tl_old", "backup/grpo_navsim_safe_pre_20261116/train_loop.py")
sp = importlib.util.spec_from_loader("tl_old", ld); OLD = importlib.util.module_from_spec(sp); sp.loader.exec_module(OLD)
import glob
n = 0
for f in sorted(glob.glob("configs/navsim/v2_teacher/grpo_vz0_b32/*_s*.py")) + sorted(glob.glob("configs/navsim/v2_teacher/grpo/*_s*.py")):
    a, b = OLD.load_grpo(f, [], False), NEW.load_grpo(f, [], False)
    assert a == b and list(a) == list(b) and "reward_weights" not in b, f
    n += 1
print(f"[load_grpo 통과] 기존 config {n} 개: 수정 전과 같은 dict(키 순서 포함), reward_weights 없음")
ref = NEW.load_grpo("configs/navsim/v2_teacher/grpo_vz0_b32/full_s0.py", [], False)
for s in (0, 1):
    g = NEW.load_grpo(f"configs/navsim/v2_teacher/grpo_safe_20261116/full_s{s}.py", [], False)
    old = NEW.load_grpo(f"configs/navsim/v2_teacher/grpo_vz0_b32/full_s{s}.py", [], False)
    d = {k for k in set(g) | set(old) if g.get(k) != old.get(k)}
    assert d == {"reward_weights"} and g["reward_weights"] == dict(ep=5.0, ttc=10.0, lk=2.0, hc=2.0, ec=5.0) and type(g["reward_weights"]) is dict, d
print("[새 config 통과] full_s0/s1: 기존 full 과 다른 키 = reward_weights 하나 (ep 5, ttc 10, lk 2, hc 2, ec 5)")
for bad in ("dict(ep=5,ttc=10,lk=2,hc=2)", "dict(ep=5,ttc=-1,lk=2,hc=2,ec=5)"):
    p = os.path.join(tempfile.mkdtemp(), "bad_cfg.py")
    open(p, "w").write(f"_base_=['{os.path.abspath('configs/navsim/v2_teacher/grpo_vz0_b32/grpo_base.py')}']\ngrpo=dict(reward_weights={bad})\n")
    try:
        NEW.load_grpo(p, [], False); raise AssertionError("거부 안 됨 " + bad)
    except SystemExit as e:
        print("  거부 확인:", bad, "→", e)
# prev_token_map 함수 단독 확인(가짜 info)
infos = [dict(navsim_token=t, is_eval_frame=True, log_name=l, timestamp=int(ts * 1e6)) for t, l, ts in
         [("a", "L", 0.0), ("b", "L", 0.5), ("c", "L", 1.0), ("d", "L", 2.0), ("e", "M", 0.5), ("x", "L", 2.5)]]
m = NEW.prev_token_map(infos, {"a", "b", "c", "d", "e"})
assert m == {"b": "a", "c": "b"}, m
print("[prev_token_map 통과]", m)
