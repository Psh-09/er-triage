# 119 현장 정보로 응급실 중증 환자 가려내기

119구급상황관리센터가 이송 전 현장 정보(나이, 의식 상태, 활력징후, 통증)만으로
중증(KTAS 1~2) 환자를 골라 권역응급센터로 보낼 수 있는지 분류 모델로 확인한다.

- 1순위 지표: Recall@55 ≥ 0.95 (정밀도 ≥ 0.8 유지)
- 데이터: Moon SH et al. (2019) _PLoS ONE_ 14(9): e0216972 부록 (CC BY 4.0), 1,267명

## 실행 환경

- Python 3.11, 수업 환경과 같은 버전 (`requirements.txt`)
- 엑셀은 파이썬 기본 기능으로 읽으므로 openpyxl 이 필요 없다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 실행 순서 (저장소 맨 위 폴더에서)

```bash
python src/01_convert.py   # data/raw 엑셀 → data/ktas.csv
python src/02_split.py     # → data/train.csv, valid.csv, test.csv
python src/03_explore.py   # → figures/fig1_mental.png, fig2_vitals.png
python src/04_baseline.py  # → results/baseline.csv (기준선 2개)
python src/05_models.py    # → scoreboard.csv (기준선 + 모델 4개)
python src/05b_scoreboard_plot.py  # → figures/fig3_scoreboard.png
python src/06_overfit.py   # → figures/fig4_overfit.png, results/overfit.csv
python src/07_threshold.py # → figures/fig5_threshold.png, results/threshold.csv
python src/08_explain.py   # → figures/fig6_importance.png, fig7_shap.png, results/importance.csv
```

이후 단계(기준선, 모델 비교, 과적합, 임계값, 해석, 최종 판정)는 진행하면서 추가한다.

## 폴더

| 경로                | 내용                                        |
| ------------------- | ------------------------------------------- |
| `CLAUDE.md`         | AI 작업 규칙                                |
| `ai_log.md`         | AI 요청 기록 (예상 → 결과 → 확인)           |
| `docs/data_card.md` | 데이터 카드                                 |
| `src/prep.py`       | 특성 목록, 데이터 불러오기, 전처리 Pipeline |
| `data/raw/`         | 원본 (수정 금지)                            |
| `figures/`          | 보고서 그림                                 |
