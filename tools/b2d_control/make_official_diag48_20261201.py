# 수정(2026-12-01): 새 파일 — HiP-AD 공식 체크포인트 진단 실행(docs/b2d_hipad_control_20261130.md §8)용 경로 파일.
#   220 중간 판정 묶음(results/b2d_agent_fix_20261130/interim_orders_20261201.json 의 b2d220.interim_route_ids, 48 경로, 44 유형 모두 포함)을
#   그 순서 그대로 bench2drive220_interleaved_20261201.xml 에서 뽑아 diag48_20261201.xml 로 쓴다(경로 정의는 바이트 그대로). 결과는 읽지 않는다.
import hashlib, json, re
R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
m = json.load(open(f"{R}/results/b2d_agent_fix_20261130/interim_orders_20261201.json"))["b2d220"]
src = open(m["xml"]).read()
blocks = {re.search(r'id="(\d+)"', b).group(1): b for b in re.findall(r"[ \t]*<route [^>]*>.*?</route>\n?", src, flags=re.S)}
ids = [k.split("_")[1] for k in m["interim_route_ids"]]
assert len(ids) == 48 and len(set(ids)) == 48 and all(i in blocks for i in ids)
head = src[:src.index("<routes")]; head += src[src.index("<routes"):].split(">", 1)[0] + ">\n"
out = head + "".join(blocks[i] if blocks[i].endswith("\n") else blocks[i] + "\n" for i in ids) + "</routes>\n"
p = f"{R}/results/b2d_hipad_control_20261130/diag48_20261201/diag48_20261201.xml"
open(p, "w").write(out)
print(p, len(re.findall("<route ", out)), hashlib.sha256(out.encode()).hexdigest()[:12])
