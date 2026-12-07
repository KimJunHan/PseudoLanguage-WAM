# 문법 적재(저장소 검사 그대로) + 기존 자유 생성 기준열(ref_bf16)의 문법 수용 여부·강제(허용 1 개) 자리 수 조사.
import os, sys, glob, collections
VLA = "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher"
sys.path.insert(0, VLA)
import b2d_teacher_shim as SH
B = SH.install(2040)
import sft_common as S
import answer_grammar_b2d as AGB
import torch
M = "/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa"
tok = S.make_processor(M, 200 * 28 * 28).tokenizer
g = AGB.load(tok, AGB.MASK_FILE)
print("grammar ok", g.info["sha256"][:12], "end", g.end)
U = set()
for k in range(len(g.allow)) if hasattr(g, "allow") else []:
    pass
for p in sorted(glob.glob("/workspace/sv/rl/teacher_lite/results_idle/ref_bf16/*.pt")):
    r = torch.load(p); ids = r["ids"][0].tolist(); P = len(ids) - 547; gen = ids[P:]
    ok, bad = g.accepts(gen + [g.end]) if hasattr(g, "end") else g.accepts(gen)
    st = g.start(); sizes = []
    for t, i in enumerate(gen):
        al = g.allowed_list(g.key(st)); sizes.append(len(al)); U.update(al)
        if i not in al:
            i = al[0]
        g.step(st, i)
    c = collections.Counter(min(s, 11) for s in sizes)
    print(os.path.basename(p), "accept", ok, bad, "forced", sizes.count(1), "sizes", sorted(c.items()))
print("union vocab", len(U), "vocab", len(tok))
