"""3단계: 탐색 그래프 2개 (Train 760명만 사용).

그림 1: 의식 상태별 중증 비율 → 의식이 흐릴수록 중증이 많은가?
그림 2: 중증/경증별 활력징후 분포 → 어떤 숫자가 두 집단을 갈라 주는가?
Valid·Test 는 보지 않는다. 그래프를 보고 규칙을 정하면 그 묶음이 '본 문제'가 되기 때문.
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False
os.makedirs('figures', exist_ok=True)

BLUE, ORANGE = '#2a78d6', '#eb6834'   # 경증 / 중증 (색약에도 구분되는 두 색)
INK, MUTED = '#333333', '#888888'

train = pd.read_csv('data/train.csv')

# ---------- 그림 1: 의식 상태별 중증 비율 ----------
names = {1: '명료', 2: '말에 반응', 3: '통증에 반응', 4: '무반응'}
# 의식 상태(1~4)별로 묶어서 중증 비율(mean)과 인원(size)을 구한다
#   severe 가 0/1 이라 평균 = 중증 비율
g = train.groupby('Mental')['severe'].agg(['mean', 'size'])
print('의식 상태별 중증 비율 (Train)')
print(g.rename(index=names).round(3))

fig, ax = plt.subplots(figsize=(7, 4))          # 그림판(fig)과 그래프 칸(ax) 만들기
x = [names[i] for i in g.index]                 # 막대 아래 이름: 1 → '명료' …
ax.bar(x, g['mean'], color=BLUE, width=0.55)
# 막대 위에 '비율(인원)' 글자 쓰기
for i, (m, n) in enumerate(zip(g['mean'], g['size'])):
    ax.text(i, m + 0.02, f'{m:.0%}\n(n={n})', ha='center', va='bottom', fontsize=9, color=INK)
# 전체 평균(19%)을 점선으로 그어, 막대가 평균보다 높은지 낮은지 보이게 한다
ax.axhline(train['severe'].mean(), color=MUTED, lw=1, ls='--',
           label=f'전체 평균 {train["severe"].mean():.0%}')
ax.legend(frameon=False, loc='upper left', fontsize=9)
ax.set_ylim(0, 1.15)
ax.set_ylabel('중증(KTAS 1~2) 비율')
ax.set_title('의식이 흐릴수록 중증 비율이 높다 (Train 760명)', color=INK)
for s in ['top', 'right']:                      # 위·오른쪽 테두리 선 지우기 (보기 깔끔하게)
    ax.spines[s].set_visible(False)
plt.tight_layout()                              # 글자가 겹치지 않게 간격 자동 조정
plt.savefig('figures/fig1_mental.png', dpi=150)
plt.close()

# ---------- 그림 2: 활력징후 분포 (중증 vs 경증) ----------
cols = [('Age', '나이(세)'), ('SBP', '수축기 혈압'), ('HR', '맥박(회/분)'),
        ('RR', '호흡수(회/분)'), ('Saturation', '산소포화도(%)'), ('NRS_pain', '통증 점수')]
fig, axes = plt.subplots(1, len(cols), figsize=(15, 4))   # 가로로 6칸
for ax, (c, label) in zip(axes, cols):
    # 경증(0) 환자의 값, 중증(1) 환자의 값을 따로 모은다. dropna(): 빈칸은 빼고 그림
    data = [train.loc[train['severe'] == k, c].dropna() for k in (0, 1)]
    # 상자그림: 상자 = 가운데 50% 범위, 흰 선 = 중앙값, 동그라미 = 동떨어진 값
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                    medianprops=dict(color='white', lw=2),
                    flierprops=dict(marker='o', markersize=3, alpha=0.4))
    for patch, col in zip(bp['boxes'], (BLUE, ORANGE)):   # 경증 파랑, 중증 주황
        patch.set_facecolor(col)
        patch.set_edgecolor(col)
    ax.set_xticks([1, 2], ['경증', '중증'])
    ax.set_title(label, fontsize=10, color=INK)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    print(f'{c:11s} 중앙값 경증 {data[0].median():6.1f}  중증 {data[1].median():6.1f}  '
          f'(측정 {len(data[0]) + len(data[1])}명)')
fig.suptitle('중증·경증별 활력징후 분포 (Train, 빈칸 제외)', color=INK)
plt.tight_layout()
plt.savefig('figures/fig2_vitals.png', dpi=150)
plt.close()
print('저장: figures/fig1_mental.png, figures/fig2_vitals.png')
