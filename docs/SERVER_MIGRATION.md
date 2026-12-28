# 서버 이전 안내 (2026-12-06 예정)

옛 서버: `smrise04`, 사용자 `hailey`, 프로젝트 경로 `/home/hailey/DeepPATHO-Generalizability`.
**새 서버에서도 사용자 이름과 경로를 똑같이 `/home/hailey/...`로 맞추는 것을 권장합니다.** 코드 일부(`scripts/egfr_camil.py`, `scripts/run_*.sh`)에 이 경로가 적혀 있고, Claude Code의 대화·메모리 폴더 이름도 경로에서 만들어집니다.

## 0. 시작 전에 확인할 것
- 새 서버 주소, 사용자 이름, 접속 방법
- 새 서버의 **여유 공간 500GB 이상** (복사량 약 425G)
- 새 서버의 GPU와 드라이버. 옛 서버: RTX PRO 5000 Blackwell, 드라이버 580.126.09, torch 2.12.0+cu130
- 옛 서버를 **언제까지 쓸 수 있는지**. 복사와 확인이 끝나기 전에는 옛 서버의 파일을 지우지 않습니다.

## 1. 복사 대상
| 대상 | 크기 | 비고 |
|---|---|---|
| `DeepPATHO-Generalizability/` | 약 329G | 코드, 설정, 결과, 데이터. 원본 슬라이드는 삭제했으므로 `patch_all_20x`(187G), `patch_all_5x`(15G), `patch_cache`(59G), `deeppath_tiles`(39G)는 **다시 만들려면 슬라이드를 새로 받아야 함** |
| `uncertainty-aware-.../data/processed/uni_v2/TCGA_LUAD` | 40G | `scripts/egfr_camil.py`가 읽음 |
| `gbmlgg_features_uni_v2/` | 50G | **서버에 하나뿐인 사본** |
| 작은 폴더들 (`deeppatho_audit`, upstream PR 등) | 약 0.6G | |
| `.claude/projects`, `uploads`, `skills`, `settings.json`, `history.jsonl` | 약 0.3G | Claude Code 대화, 메모리, 회의 녹취 업로드 |
| `.cache/huggingface/hub`의 UNI2-h, UNI | 약 5G | 없으면 HF 토큰으로 다시 받아야 함 |

복사하지 **않는** 것: 로그인 정보와 토큰(`.claude/.credentials.json`, `.cache/huggingface/token`), `miniconda3`(32G, 새로 설치).

## 2. 복사 (옛 서버에서 실행)
```bash
cd /home/hailey/DeepPATHO-Generalizability
bash scripts/migrate_to_new_server.sh hailey@새서버주소          # 미리보기
bash scripts/migrate_to_new_server.sh hailey@새서버주소 go       # 복사 (끊기면 다시 실행)
bash scripts/migrate_to_new_server.sh hailey@새서버주소 verify   # 체크섬 비교 (오래 걸림)
```
오래 걸리므로 `tmux` 안에서 실행하면 노트북 연결이 끊겨도 계속됩니다.
옛 서버에서 새 서버로 SSH 접속이 되어야 합니다.

| 평균 속도 | 425G 복사 시간 (계산값) |
|---|---|
| 110MB/s (1Gbps 유선망) | 약 1시간 |
| 30MB/s | 약 4시간 |
| 10MB/s | 약 12시간 |

## 3. 새 서버 환경
- 환경 기록: `docs/env/base_conda_2026-12-05.yml`, `base_pip_freeze_2026-12-05.txt` (Python 3.13.13), `tf23_pip_freeze_2026-12-05.txt` (Python 3.8.20, DeepPATHO 원본 코드용)
- GPU에 맞는 torch를 먼저 설치한 뒤 나머지 패키지를 설치합니다. `openslide`는 시스템 라이브러리가 필요할 수 있습니다.
- Hugging Face는 새 서버에서 다시 로그인합니다 (UNI2-h는 승인된 계정 필요).

### 동작 확인
```bash
cd /home/hailey/DeepPATHO-Generalizability
PYTHONPATH=src python scripts/verify_5x_blocks.py        # PROBLEMS 0 이어야 함
PYTHONPATH=src python scripts/egfr_abmil_patchcount.py --conds A --seeds 42 --out /tmp/check_abmil
# 기대값: balanced F1 0.676, PR-AUC w 0.872 (GPU가 다르면 소수점 아래가 조금 다를 수 있음)
```
`scripts/verify_all_patches.py`는 슬라이드 없이 실행됩니다.

## 4. Claude Code 대화 옮기기
1. 새 서버에 Claude Code를 설치하고 로그인합니다. 옛 서버 버전: 2.1.270. 같은 버전 이상을 권장합니다.
2. 위 복사 스크립트가 `~/.claude/projects/`를 함께 옮깁니다.
   - 대화: `~/.claude/projects/-home-hailey-DeepPATHO-Generalizability/d4eb5340-2bec-4f82-b1e8-19d493984462.jsonl`
   - 메모리: 같은 폴더의 `memory/`
3. 새 서버에서:
```bash
cd /home/hailey/DeepPATHO-Generalizability
claude --resume /home/hailey/.claude/projects/-home-hailey-DeepPATHO-Generalizability/d4eb5340-2bec-4f82-b1e8-19d493984462.jsonl
```
주의 (공식 문서 기준, https://code.claude.com/docs/en/sessions):
- 다른 컴퓨터로 대화를 옮기는 **공식 export/import 절차는 문서에 없습니다.** `.jsonl` 경로로 재개하는 방법은 문서에 있습니다.
- VS Code 확장의 대화 목록에 나타나는지는 확인하지 못했습니다. 안 보이면 VS Code의 터미널에서 위 명령을 씁니다.
- 대화 재개가 안 되어도 `memory/`가 있으면 새 대화에서 작업 내용을 이어갈 수 있습니다. 첫 메시지: "docs/SERVER_MIGRATION.md와 메모리를 읽고 이어서 해줘".
- 오래된 대화 파일은 기본 30일 뒤 자동 삭제됩니다(`cleanupPeriodDays`). 메모리는 삭제 대상이 아닙니다.

## 5. 이전 전에 해두면 좋은 것
- 코드 백업: 커밋하지 않은 스크립트가 많습니다. GitHub에 올려 두면 안전합니다 (`reports/`, `data/`, `runs/`는 `.gitignore`로 제외됨).
- 실행 중인 작업이 없는지 확인: `nvidia-smi`, `pgrep -af python`

## 6. 이전 후
- 새 서버 확인이 끝나기 전에는 옛 서버를 정리하지 않습니다.
- 옛 서버를 반납할 때 `.claude/.credentials.json`, Hugging Face 토큰 로그아웃/삭제.
