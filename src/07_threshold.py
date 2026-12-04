"""7단계: 임계값 실험 (최종 모델 XGBoost 깊이 2, prep.make_final_model).

※ 처음에는 랜덤 포레스트(잎 5)로 돌렸고, 그 결과는 ai_log.md 4차시 10:05 줄에 있다.

확률이 임계값 이상이면 '중증 → 권역센터'로 판단한다.
임계값마다 Valid 의 정밀도, 재현율, 판단 인원, 비용(FN 10 + FP 2.5)을 본다.
비용 기준 임계값 = FP 비용 / (FN 비용 + FP 비용) = 2.5 / 12.5 = 0.2
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prep import K, load, make_final_model

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False
BLUE, ORANGE, INK, MUTED = '#2a78d6', '#eb6834', '#333333', '#888888'
FN_COST, FP_COST = 10, 2.5

Xtr, ytr = load('train')
Xva, yva = load('valid')
pipe = make_final_model().fit(Xtr, ytr)   # 최종 모델을 Train 으로 학습
prob = pipe.predict_proba(Xva)[:, 1]   # Valid 환자마다 중증 확률
y = yva.to_numpy()                      # 정답 (계산하기 쉽게 numpy 배열로)

rows = []
for t in [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]:
    pred = prob >= t                          # 확률이 임계값 이상이면 중증으로 판단
    tp = int((pred & (y == 1)).sum())         # 중증이라 했고 진짜 중증 (잡음)
    fp = int((pred & (y == 0)).sum())         # 중증이라 했는데 경증 (헛다리)
    fn = int((~pred & (y == 1)).sum())        # 경증이라 했는데 중증 (놓침). ~ 는 '아님'
    rows.append({
        '임계값': t, '판단 인원': int(pred.sum()), '판단 비율': pred.mean(),
        '정밀도': tp / max(pred.sum(), 1), '재현율': tp / y.sum(),
        '잡은 중증': tp, '놓친 중증(FN)': fn, '헛다리(FP)': fp,
        '비용': FN_COST * fn + FP_COST * fp,
    })
res = pd.DataFrame(rows)
res.to_csv('results/threshold.csv', index=False)
print(res.round(3).to_string(index=False))

# 판단 인원이 K=55 에 가장 가까운 임계값 (촘촘하게 찾기)
# 0.05 부터 0.89 까지 0.01 간격으로 임계값을 바꿔 보며, 판단 인원이 55명에 가장 가까운 값을 찾는다
grid = np.round(np.arange(0.05, 0.9, 0.01), 2)
n_flag = [(prob >= t).sum() for t in grid]
t55 = grid[int(np.argmin([abs(n - K) for n in n_flag]))]
print(f'\n판단 인원이 {K}명에 가장 가까운 임계값: {t55} ({int((prob >= t55).sum())}명)')
print(f'비용이 가장 낮은 임계값(표 안에서): {res.loc[res["비용"].idxmin(), "임계값"]}')

# ---------- 그래프 ----------
fig, ax = plt.subplots(figsize=(8, 4.3))
ax.plot(res['임계값'], res['재현율'], '-o', color=ORANGE, lw=2, ms=6, label='재현율 (중증을 잡은 비율)')
ax.plot(res['임계값'], res['정밀도'], '-o', color=BLUE, lw=2, ms=6, label='정밀도 (보낸 환자 중 진짜 중증)')
for t, n, r in zip(res['임계값'], res['판단 인원'], res['재현율']):
    ax.text(t, r + 0.04, f'{n}명', ha='center', fontsize=8, color=MUTED)
ax.axvline(0.2, color=MUTED, ls='--', lw=1)
ax.text(0.205, 0.04, '비용 기준 0.2', fontsize=9, color=MUTED)
ax.axvline(t55, color=MUTED, ls=':', lw=1)
ax.text(t55 + 0.005, 0.12, f'{K}명 지점 {t55}', fontsize=9, color=MUTED)
ax.set_xlabel('임계값 (이 확률 이상이면 중증으로 판단)')
ax.set_ylim(0, 1.1)
ax.set_title('임계값에 따른 재현율·정밀도 (XGBoost 깊이 2, Valid 253명)', color=INK)
ax.legend(frameon=False, loc='center right', fontsize=9)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig('figures/fig5_threshold.png', dpi=150)
print('저장: figures/fig5_threshold.png, results/threshold.csv')
