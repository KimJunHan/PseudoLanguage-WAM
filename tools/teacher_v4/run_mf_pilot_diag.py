# 수정(2026-12-03): 교사 v4 설계 근거용 진단 — MF-PCG 1F·4F 파일럿 E 생성(이미 완료)을 원 채점기 eval_mf 그대로 채점.
# 원 도구 무수정. 출력만 results/teacher_v4_20261203/ 로 돌린다(원 판정 파일 mf_judge_pilot.json 과 겹치지 않게). 섞기판(4F_shuf)은 생성 0 행이라 없음.
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geom_accuracy"))
import tga_common as G
import eval_mf
ORIG = G.OUT; NEW = os.path.join(ROOT, "results/teacher_v4_20261203")
_ls = G.load_sets
def load_sets():
    G.OUT = ORIG
    d = _ls()
    G.OUT = NEW
    return d
G.load_sets = load_sets
R = os.path.join(ORIG, "pilot_{}/gen_eval_{}.jsonl")
sys.argv = ["eval_mf", "--arm4", R.format("4F", "4F"), "--arm1", R.format("1F", "1F"), "--tag", "v4diag_noshuf"]
eval_mf.main()
