"""5단계: 모델 4개를 같은 Train 으로 학습하고 같은 Valid 로 채점해 scoreboard.csv 를 만든다.

- 모든 모델은 [결측 채우기 → 스케일링 → 모델] Pipeline 으로 묶는다 → 기준값은 Train 에서만.
- 1순위 지표 Recall@55: 중증 확률이 높은 55명 안에 진짜 중증 49명 중 몇 명이 들어왔나.
- 데이터가 작아 Valid 점수가 흔들리므로, Train+Valid 1,013명으로 5-fold 교차 검증도 함께 적는다.
  (fold 마다 인원이 약 203명이라 K 도 같은 비율 21.7% 로 맞춘다)
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from prep import FEATURES, K, K_RATE, at_k, load, make_preprocessor

Xtr, ytr = load('train')   # 문제집: 특성(Xtr), 정답(ytr)
Xva, yva = load('valid')   # 모의고사
valid_raw = pd.read_csv('data/valid.csv')   # 부분 집단(119 이송, 의식 명료)을 고르기 위해서만 사용

# 비교할 모델 4개 (학생이 고른 목록). 설정값은 수업 03-classification 과 비슷하게
MODELS = {
    # 특성마다 가중치를 곱해 더한 점수를 확률로 바꿈. max_iter: 답을 찾을 때까지 최대 반복 횟수
    '로지스틱 회귀': LogisticRegression(max_iter=5000),
    # 트리 300개의 다수결. min_samples_leaf=5: 잎 하나에 환자가 최소 5명 (너무 잘게 쪼개지 않기)
    '랜덤 포레스트': RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42),
    # 앞 트리가 틀린 걸 다음 트리가 보완. max_depth=4: 트리 하나가 질문을 최대 4번
    'XGBoost': xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                 random_state=42, eval_metric='logloss'),
    # 가장 비슷한 환자 15명을 찾아 그중 중증 비율을 확률로 씀
    'KNN': KNeighborsClassifier(n_neighbors=15),
}


def make_pipe(model):
    """[빈칸 채우기 → 스케일링 → 모델] 을 한 덩어리로. fit 하면 세 단계가 Train 으로 차례로 학습된다."""
    return Pipeline([('pre', make_preprocessor()), ('clf', model)])


def cv_recall_at_k(model):
    """Train+Valid 를 5조각으로 나눠 돌아가며 채점한 Recall@K 의 평균과 표준편차."""
    X = pd.concat([Xtr, Xva], ignore_index=True)   # Train + Valid 를 이어 붙여 1,013명
    y = pd.concat([ytr, yva], ignore_index=True)
    scores = []
    # 1,013명을 5조각으로 나눠, 조각마다 '나머지 4조각으로 학습 → 그 조각으로 채점' 을 반복
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y):
        pipe = make_pipe(model).fit(X.iloc[tr], y.iloc[tr])
        s = pipe.predict_proba(X.iloc[te])[:, 1]
        k = round(K_RATE * len(te))   # 조각이 약 203명이라 K 도 21.7% 비율로 (약 44명)
        scores.append(at_k(y.iloc[te], s, k)[0])
    return np.mean(scores), np.std(scores)


rows = []
for name, model in MODELS.items():   # 모델 하나씩 학습·채점
    pipe = make_pipe(model).fit(Xtr, ytr)          # Train 으로 학습
    # predict_proba(...)[:, 1]: 환자마다 '중증일 확률' (0~1)
    s_tr = pipe.predict_proba(Xtr)[:, 1]
    s_va = pipe.predict_proba(Xva)[:, 1]
    p_va = (s_va >= 0.5).astype(int)            # 기본 임계값 0.5 로 자른 판단 (임계값 조정은 07 에서)
    r_k, p_k = at_k(yva, s_va, K)
    r_k_tr, _ = at_k(ytr, s_tr, round(K_RATE * len(ytr)))   # 과적합 확인용 Train 점수
    cv_m, cv_s = cv_recall_at_k(model)

    # 부분 집단: Valid 전체에서 상위 55명으로 뽑혔는지를 기준으로, 그 집단의 중증을 얼마나 잡았나
    cut = np.sort(s_va)[::-1][K - 1]   # 55번째로 높은 확률 = 상위 55명에 드는 최소 점수
    picked = s_va >= cut               # 상위 55명에 뽑혔는지 (True/False)
    sub = {}
    for label, m in [('119 이송', valid_raw['Arrival mode'] == 2), ('의식 명료', valid_raw['Mental'] == 1)]:
        m = m.to_numpy()
        sev = (yva.to_numpy() == 1) & m   # 그 집단의 중증 환자
        sub[label] = f'{int((sev & picked).sum())}/{int(sev.sum())}'

    rows.append({
        '모델': name, '종류': '모델',
        '정밀도': precision_score(yva, p_va, zero_division=0), '재현율': recall_score(yva, p_va),
        'F1': f1_score(yva, p_va), 'AUC': roc_auc_score(yva, s_va),
        'Recall@55': r_k, 'Precision@55': p_k,
        'CV Recall@K 평균': cv_m, 'CV Recall@K 표준편차': cv_s,
        'Train Recall@K': r_k_tr,
        '119 이송 중증 잡음': sub['119 이송'], '의식 명료 중증 잡음': sub['의식 명료'],
        '중증 판단 인원': int(p_va.sum()),
    })
    print(f'{name:8s} Recall@55 {r_k:.3f}  Precision@55 {p_k:.3f}  AUC {roc_auc_score(yva, s_va):.3f}  '
          f'CV {cv_m:.3f}±{cv_s:.3f}  Train {r_k_tr:.3f}')

# 기준선과 합쳐 1순위 지표(Recall@55) 순으로 정렬. 사람 규칙은 순위가 없어 '재현율'로 비교 위치를 표시
# 기준선 결과(04_baseline.py)와 모델 결과를 한 표로 합친다
board = pd.concat([pd.read_csv('results/baseline.csv'), pd.DataFrame(rows)], ignore_index=True)
board['비교 점수'] = board['Recall@55'].fillna(board['재현율'])
board = board.sort_values('비교 점수', ascending=False).reset_index(drop=True)
board.insert(0, '순위', range(1, len(board) + 1))
board.drop(columns='비교 점수').to_csv('scoreboard.csv', index=False)
print()
print(board.drop(columns='비교 점수').round(3).to_string(index=False))
