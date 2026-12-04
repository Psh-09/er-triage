"""6단계: 과적합 실험. 하이퍼파라미터 하나를 바꿔 가며 Train 과 Valid 점수를 나란히 본다.

- XGBoost max_depth: 1, 2, 3, 4(지금), 6, 8   → 클수록 복잡 (과적합 쪽)
- 랜덤 포레스트 min_samples_leaf: 1, 2, 5(지금), 10, 20, 50  → 작을수록 복잡 (과적합 쪽)
나머지 설정은 05_models.py 와 같다. 점수는 Recall@K (Valid 는 K=55, Train 은 같은 비율 21.7%).
Valid 253명은 흔들림이 커서 Train+Valid 5-fold 교차 검증 평균도 함께 그린다.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from prep import K, K_RATE, at_k, load, make_preprocessor

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False
BLUE, ORANGE, INK, MUTED = '#2a78d6', '#eb6834', '#333333', '#888888'

Xtr, ytr = load('train')
Xva, yva = load('valid')
Xall = pd.concat([Xtr, Xva], ignore_index=True)
yall = pd.concat([ytr, yva], ignore_index=True)


def scores(model):
    """한 설정으로 (Train 점수, Valid 점수, 교차 검증 평균) 을 구한다."""
    pipe = Pipeline([('pre', make_preprocessor()), ('clf', model)]).fit(Xtr, ytr)
    # Train 점수: 배운 문제를 다시 풀린 점수. Valid 보다 훨씬 높으면 외웠다는 뜻(과적합)
    tr = at_k(ytr, pipe.predict_proba(Xtr)[:, 1], round(K_RATE * len(ytr)))[0]
    va = at_k(yva, pipe.predict_proba(Xva)[:, 1], K)[0]
    cv = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xall, yall):
        p = Pipeline([('pre', make_preprocessor()), ('clf', model)]).fit(Xall.iloc[a], yall.iloc[a])
        cv.append(at_k(yall.iloc[b], p.predict_proba(Xall.iloc[b])[:, 1], round(K_RATE * len(b)))[0])
    return tr, va, np.mean(cv)


# 실험 이름: (바꿔 볼 값들, 3차시에 쓴 값, 값을 받아 모델을 만드는 함수)
#   lambda v: ... 는 '값 v 를 넣으면 그 설정의 모델을 만들어 주는' 짧은 함수
EXPERIMENTS = {
    'XGBoost max_depth': ([1, 2, 3, 4, 6, 8], 4, lambda v: xgb.XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=v, random_state=42, eval_metric='logloss')),
    '랜덤 포레스트 min_samples_leaf': ([1, 2, 5, 10, 20, 50], 5, lambda v: RandomForestClassifier(
        n_estimators=300, min_samples_leaf=v, random_state=42)),
}

rows = []
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
for ax, (title, (values, now, make)) in zip(axes, EXPERIMENTS.items()):
    res = [scores(make(v)) for v in values]   # 값마다 학습·채점 (6번)
    tr, va, cv = zip(*res)                    # 결과를 Train 줄, Valid 줄, CV 줄로 나눔
    for v, a, b, c in zip(values, tr, va, cv):
        rows.append({'실험': title, '값': v, 'Train Recall@K': a, 'Valid Recall@55': b, 'CV Recall@K 평균': c})
        print(f'{title:28s} {v:3d}  Train {a:.3f}  Valid {b:.3f}  CV {c:.3f}  차이 {a - b:+.3f}')
    x = range(len(values))   # 값 간격이 고르지 않아 순서대로 같은 간격에 놓는다
    ax.plot(x, tr, '-o', color=ORANGE, lw=2, ms=6, label='Train')
    ax.plot(x, va, '-o', color=BLUE, lw=2, ms=6, label='Valid')
    ax.plot(x, cv, '--', color=MUTED, lw=1.5, label='교차 검증 평균')
    ax.axvline(values.index(now), color=MUTED, lw=1, ls=':')   # 3차시에 쓴 값 위치 표시
    ax.text(values.index(now), 0.04, ' 3차시 값', fontsize=9, color=MUTED)
    ax.set_xticks(list(x), [str(v) for v in values])
    ax.set_xlabel(title.rsplit(' ', 1)[1] + ('  (오른쪽일수록 복잡)' if 'XGB' in title else '  (왼쪽일수록 복잡)'))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Recall@K')
    ax.set_title(title, color=INK)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
axes[0].legend(frameon=False, loc='lower right', fontsize=9)
fig.suptitle('과적합 실험: 복잡할수록 Train 은 오르지만 Valid 는?', color=INK)
plt.tight_layout()
plt.savefig('figures/fig4_overfit.png', dpi=150)
pd.DataFrame(rows).to_csv('results/overfit.csv', index=False)
print('저장: figures/fig4_overfit.png, results/overfit.csv')
