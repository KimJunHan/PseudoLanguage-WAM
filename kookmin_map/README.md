# Kookmin Campus Autonomous Driving Testbed

> **EN** — HD-map building from a single campus drive (Sonata DN8 test vehicle), a CARLA 0.9.15 + Autoware digital twin of Kookmin University,
> HiP-AD (Bench2Drive) end-to-end model as a 3D detector / driver, risk-constrained residual RL (PPO-Lagrangian) for pop-out & construction scenarios,
> and camera-perception studies on the real vehicle rig. Code comments are in Korean.

국민대학교 캠퍼스를 대상으로 한 자율주행 연구 테스트베드 소스 일체이다.

> **위치**: 이 폴더(`kookmin_map/`)는 학위 논문 저장소 PseudoLanguage-WAM 안에 통합된 캠퍼스 지도·시뮬레이션·강화학습 부분이다.
> WAM(LaQ-AD) 폐루프 실험(`rl/wam_cl/`)은 저장소 루트의 `bench2drive/`(B2D 평가기·에이전트)를 쓴다. 스크립트의 `third_party/PseudoLanguage-WAM` 경로는 저장소 루트를 뜻한다.
> 체크포인트·지도·실험 결과는 Hugging Face `SelfDriving-VLA/laq-ad-local-pc` 의 `kookmin_map/` 폴더(비공개)에 같은 버전으로 있다. 버전은 git 태그 `kookmin-map-vYYYY-MM-DD` 로 맞춘다.

| 구성 | 위치 | 내용 |
|---|---|---|
| HD 지도 자동 구축 | `sonata/hdmap/`, `sonata/map/tools/`, `sonata/slam/` | 주행 bag → GLIM SLAM → RTK 정합 → 3D 자동 라벨 → RGB 분할 → 벡터 지도 → Lanelet2 → HiP-AD 지도 |
| 시뮬레이션 | `scripts/`, `config/`, `ros/` | CARLA 국민대 월드 로드, Autoware 연동, HiP-AD ROS 2 노드, 돌발 시나리오 |
| HiP-AD 검출기 하네스 | `calib.py`, `hipad_runner.py`, `sweep.py`, `aw_convert.py` | 카메라 리그 변화(조건 A/B)에 따른 단안 3D 검출 실험 |
| 잔차 강화학습 | `rl/` | PID 위 PPO 잔차 + 가림 인지 관측 + 위험 제약(PPO-Lagrangian, RSS cost, 기준 운전 정규화 예산) + 진입 이후 통과 폭 관측·교착 벌점(post); CARLA 폐루프 평가 `rl/carla_rl_eval.py` |
| 물체 밀집(dense) 이어 학습 | `rl/run_dense_ft*.sh`, `rl/eval_*_all.sh` | 주차 행렬·보행자 무리·대향 버스 추가 시나리오에서 이어 학습(ft → ft2) |
| 시험 보고서·발표 | `report/` | `make_report.sh <정책>` → 2D + CARLA 시험 PDF 자동 생성, `make_stats_ctrl.py` · `make_fig_ctrl.py` · `make_ppt.py` 발표 자료 |
| WAM 하위 제어 | `rl/pid_track/`, `rl/wam_cl/`, `rl/teacher_lite/` | WAM 궤적 추종: B2D PID → 계층 제어(MPC + PP·PID, 페달 역맵) + 잔차 PPO, B2D 폐루프 제어기 교체·안전 병합, 교사 고속 서버 |
| 인지 실험 (StradVision 4 문제 캠퍼스 판) | `scripts/p1_kookmin.py`, `problem2_probe.py`, `p4_kookmin.py`, `docs/` | 실차 리그 거리 편향·보정, 미학습 물체, 라벨링 정책 |
| 실행 환경 | `docker/`, `docker-compose.yml`, `env/` | CARLA 0.9.15 + ROS 2 Humble/Autoware + HiP-AD venv |

## 빠른 시작
```bash
cp env/.env.example .env
sudo bash docker/install_sysctl.sh
docker compose build sv && docker compose up -d
docker compose exec sv bash
python smoke_test.py --dummy
```
자세한 버전·설치는 [`env/ENVIRONMENT.md`](env/ENVIRONMENT.md), 개발 메모는 [`CLAUDE.md`](CLAUDE.md).

## 데이터·모델 (Hugging Face)
코드 저장소에는 데이터가 없다. 지도·CARLA 월드·실험 로그는 HF dataset, 강화학습 체크포인트는 HF model 저장소에 있다 (`release/upload_hf.sh`).
- 지도는 `~/autoware_data/maps/` 아래에 풀어 두면 `docker-compose.yml` 이 `/root/autoware_data` 로 마운트한다.
- HiP-AD 체크포인트(`hipad_stage2.pth`)는 [HiP-AD 원 저장소](https://github.com/nullmax-vision/HiP-AD) 안내에 따라 받는다.

## 주요 결과 (2026-11-30, 자세한 내용: `sonata/hdmap/paper/kookmin_hdmap_stages.pdf`)
- 잔차 RL: PPO 53.4 % → PPO + occl + rlag 68.2 % 성공률 (8 시나리오, p = 0.002), 충돌 2.3 → 1.6 %. 공사·차로 폐쇄는 미해결.
- 실차 리그 단안 거리: 학습 화각 크롭 + 리그별 1차 보정으로 편향 0.0 %, |오차| 1.9 %.
- 라벨링 정책: Ignore 띠로 라벨러 간 GT↔배경 뒤집힘 9.7 → 0.2 % (지하 주차장).

## 추가 결과 (2026-12-02 ~ 12-08, 발표 자료: HF `kookmin_map/data/paper/kookmin_hdmap_rl_presentation.pdf`)
- 물체 밀집(dense): 최종 정책이 2D dense 30.2 % 로 무너짐 → 이어 학습 ft2(s0) CARLA dense 50.8 → 80.8 %, 기본 90.0 % 유지. 시드 편차 큼(2D dense 40–82 %).
- WAM 궤적 추종 벤치마크(216 회): cascade + 잔차 PPO 횡오차 0.08 m, jerk 4.2 (B2D PID 0.13 m, 13.4).
- WAM B2D 폐루프 6 경로(제어기만 교체): DS B2D PID 83.5 → cascade 72.3 → + 잔차 52.4. 원인 = 급정지 계획에 대한 제동 지연·약함, 잔차의 학습 분포.
- 안전 병합(`WAM_SAFE=1`, 조향 cascade · 정지·출발 B2D 규칙): 병합만 DS 68.7 → + 출발 보조(`WAM_SAFE_LAUNCH=1`) **86.7** (B2D PID 83.5 보다 높음, RC 100). 제동 유지(`WAM_SAFE_HOLD=0.5`) 추가는 72.4 로 나빠져 채택 안 함.
- 교사·학생 경량화(재학습 없음, `rl/teacher_lite/context_engine.py`, `token_reduce.py`): 최종 모델 방식(답 생성 없이 Qwen 18 층 문맥) 448×896 × 6 장 교사 호출 442 ms (지금 v2 답 생성 4,129 ms). 논문 토큰 축소(HiSC·SMVP·Geo3DPruner 형)는 25 % 병합만 정밀도 경계선(−40 ms). 학생 틱 단계 측정 `rl/wam_cl/stage_timer.py`: 병목은 CPU 전처리 → `WAM_LITE_PRE=1`(`rl/wam_cl/student_lite.py`, JPEG 병렬 + GPU 전처리) 로 학생 496 → 206 ms/틱, 같은 6 경로 DS 86.7 그대로, 벽시계/게임 21 → 15 배. `WAM_LITE_IO=1` 은 시각화·매 틱 json 끔.
- 교사·학생 동시 50 ms/틱(12-08, 재학습 없음): 교사 bf16 + 시각 경로 `torch.compile` + LM W8A8(down_proj 제외, torchao) → 403 → 308 ms/호출, fp32 기준 영상 cos 0.898(bf16 자체 0.897). 시각 SmoothQuant W8A8 은 0.84, ShortGPT 블록 가지치기는 bf16 대비 cos 0.58–0.70 → 채택 안 함(`rl/teacher_lite/bench_quant.py`). 학생: 폐루프 디코더의 시간 뱅크 10 개(0.5 s 간격) 때문에 P 틱마다 추론하고 run_step 을 P 만큼 전진하면 추론 틱 출력이 20 Hz 와 비트 동일 → `WAM_STUDENT_HZ=2/4/10` + `WAM_STUDENT_GRAPH=1`(CUDA Graph, 145 → 76 ms/호출, `rl/wam_cl/student_graph.py`, 검증 `check_student_graph.py`). 동시 실행(`rl/wam_cl/bench_joint.py`, 한 GPU, 폐루프 기록 240 틱 재생) 평균 ms/틱: 20 Hz 원래 248 → 10 Hz 95.7 → 4 Hz 57.5 → **2 Hz 44.0**; 교사 호출 틱은 최대 ~450 ms(동기 호출). 6 경로 폐루프 DS(안전 병합 + 출발 보조): 10 Hz 86.7 · 4 Hz 86.7(경로별 점수까지 20 Hz 와 같음) · 2 Hz 68.8(급정거·보행자 경로 충돌) → 권장 `WAM_STUDENT_HZ=4`(평균 55–58 ms/틱).

```bash
# WAM 폐루프 (sv 컨테이너, 호스트 CARLA 2500, 경로는 절대 경로)
WAM_LITE_PRE=1 WAM_LITE_IO=1 WAM_SAFE=1 WAM_SAFE_LAUNCH=1 bash rl/wam_cl/run_cl.sh <이름> $PWD/rl/wam_cl/routes_ctrl6.xml $PWD/rl/wam_cl/wam_cascade_agent.py
python3 report/make_stats_ctrl.py && python3 report/make_fig_ctrl.py
```

## 재현 경로 요약
```bash
python3 rl/train_compare.py --algo ppo --seed 0 --steps 1500000 --reward_v 6 --mods occl,rlag   # → rl/runs_v6/ppo+occl+rlag_s0/
python3 rl/summary_ablation.py
python3 rl/diag_fail.py runs_v6/ppo+occl+rlag_s0                    # 공사·폐쇄 실패 원인 분해
python3 scripts/load_kookmin_world.py && python3 rl/carla_rl_eval.py --policies base,ppo+occl+rlag_s0 --eps 5   # CARLA 국민대 3D 폐루프
python3 scripts/p1_kookmin.py --out logs/p1k.csv && python3 scripts/p1_range_correction.py logs/p1k.csv
python3 scripts/p4_kookmin.py --out logs/p4k_garage --road garage --layouts 40
```

## 공개하지 않는 것
원시 주행 bag·카메라 영상(보행자·번호판 개인정보), VWorld API 키(`VWORLD_KEY` 환경변수로 주입), 제3자 체크포인트·문서.

## 라이선스
소스 코드: Apache License 2.0 (`LICENSE`). 지도·실험 데이터(Hugging Face dataset): CC BY 4.0. 강화학습 체크포인트(Hugging Face model): Apache-2.0.
지도 일부는 국토교통부 공간정보 오픈플랫폼(VWorld) 정사영상·수치지도를 참고해 만들었다 (출처: 공간정보 오픈플랫폼 브이월드).
의존 프로젝트는 각자의 라이선스를 따른다: CARLA (MIT, 에셋 CC-BY), Autoware (Apache-2.0), HiP-AD (원 저장소 라이선스, 체크포인트는 포함하지 않음), Stable-Baselines3 (MIT).
스크립트의 절대 경로는 `/home/user/...` 로 바꿔 두었으니 자기 환경에 맞게 고쳐 쓴다.
