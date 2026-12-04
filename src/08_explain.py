"""8단계: 최종 모델(XGBoost 깊이 2)이 어떤 열을 보고 판단했는지 확인한다.

두 가지 방법
1) 특성 중요도(gain): 트리가 그 열로 질문했을 때 예측이 평균적으로 얼마나 좋아졌나. → '얼마나 많이 썼나'
2) SHAP: 환자 한 명 한 명마다 '이 열 값 때문에 중증 쪽으로 몇 점 밀렸나' 를 나눠서 계산한다.
   → '얼마나 많이 썼나' + '어느 방향(중증 쪽 / 경증 쪽)으로 썼나' 를 함께 보여 준다.
   SHAP 값이 + 면 중증 쪽, - 면 경증 쪽으로 밀었다는 뜻.

SHAP 은 Valid 253명으로 계산한다 (모델이 배우지 않은 환자에게 실제로 어떻게 판단했는지 보려고).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from prep import FEATURES, load, make_final_model

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False
BLUE, INK, MUTED = '#2a78d6', '#333333', '#888888'

KOR = {'Sex': '성별', 'Age': '나이', 'Injury': '외상 여부', 'Mental': '의식 상태', 'Pain': '통증 여부',
       'NRS_pain': '통증 점수', 'SBP': '수축기 혈압', 'DBP': '이완기 혈압', 'HR': '맥박', 'RR': '호흡수',
       'BT': '체온', 'Saturation': '산소포화도', 'vital_unmeasurable': '측불 표시'}
names = [KOR[f] for f in FEATURES]

Xtr, ytr = load('train')
Xva, yva = load('valid')
pipe = make_final_model().fit(Xtr, ytr)
model = pipe.named_steps['clf']                      # XGBoost 부분만 꺼냄
Xva_t = pipe.named_steps['pre'].transform(Xva)       # Valid 를 빈칸 채우기·스케일링까지 한 상태로

# ---------- 1) 특성 중요도 (gain) ----------
gain = pd.Series(model.get_booster().get_score(importance_type='gain'))
gain.index = [names[int(i[1:])] for i in gain.index]   # XGBoost 는 열 이름을 f0, f1 … 로 부른다
gain = (gain / gain.sum()).reindex(names).fillna(0)     # 비율로 바꿈 (합 = 1). 한 번도 안 쓴 열은 0

# ---------- 2) SHAP ----------
explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(Xva_t)                      # (253명 × 13열) SHAP 값
mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=names)   # 열마다 평균 |SHAP| = 영향력 크기

# 방향: '열 값이 클수록 SHAP 이 + 인가 - 인가' 를 상관계수로 본다 (+ 면 값이 클수록 중증 쪽)
#   (모델이 한 번도 쓰지 않은 열은 SHAP 이 모두 0 이라 방향을 계산할 수 없으니 0 으로 둔다)
direction = pd.Series([np.corrcoef(Xva_t[:, j], sv[:, j])[0, 1]
                       if np.std(Xva_t[:, j]) > 0 and np.std(sv[:, j]) > 0 else 0
                       for j in range(len(names))], index=names)

table = pd.DataFrame({'gain 비율': gain, '평균 |SHAP|': mean_abs, '방향(값↑일 때)': direction})
table = table.sort_values('평균 |SHAP|', ascending=False)
table['방향 해석'] = np.where(table['방향(값↑일 때)'] > 0.1, '값이 클수록 중증 쪽',
                         np.where(table['방향(값↑일 때)'] < -0.1, '값이 클수록 경증 쪽', '뚜렷하지 않음'))
table.to_csv('results/importance.csv')
print(table.round(3).to_string())

# ---------- 그림 6: 중요도 막대 (gain 과 SHAP 나란히) ----------
order = table.index[::-1]   # 가로 막대는 아래부터 그려지므로 뒤집기
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
axes[0].barh(order, table.loc[order, '평균 |SHAP|'], color=BLUE, height=0.6)
axes[0].set_title('SHAP: 평균 영향력 (Valid 253명)', color=INK)
axes[0].set_xlabel('평균 |SHAP| (클수록 판단에 많이 쓰임)')
axes[1].barh(order, table.loc[order, 'gain 비율'], color=MUTED, height=0.6)
axes[1].set_title('XGBoost 특성 중요도 (gain 비율)', color=INK)
axes[1].set_xlabel('비율 (합 = 1)')
for ax in axes:
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig('figures/fig6_importance.png', dpi=150)
plt.close()

# ---------- 그림 7: SHAP 점 그림 (방향까지) ----------
# 점 하나 = 환자 한 명. 가로 위치 = SHAP 값(오른쪽이면 중증 쪽), 색 = 그 열의 값(빨강 높음, 파랑 낮음)
plt.figure()
shap.summary_plot(sv, Xva_t, feature_names=names, show=False, plot_size=(8, 5.5))
plt.title('SHAP: 열 값이 높을 때(빨강) 중증 쪽(오른쪽)으로 미는가?', color=INK, fontsize=11)
plt.tight_layout()
plt.savefig('figures/fig7_shap.png', dpi=150)
plt.close()
print('저장: figures/fig6_importance.png, figures/fig7_shap.png, results/importance.csv')
