"""순위표 막대그래프 (보고서 필수 그림).

막대 = Valid Recall@55, 가는 선 = 5-fold 교차 검증 평균 ± 표준편차.
사람 규칙은 순위가 없어 '규칙이 고른 51명 기준 재현율'을 따로 표시한다.
"""
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False
BLUE, GRAY, INK, MUTED = '#2a78d6', '#b4b2a9', '#333333', '#888888'

b = pd.read_csv('scoreboard.csv')
# 막대 길이: Recall@55. 사람 규칙은 Recall@55 가 비어 있어 대신 재현율을 쓴다 (fillna = 빈칸 채우기)
b['점수'] = b['Recall@55'].fillna(b['재현율'])
b = b.sort_values('점수')   # 가로 막대는 아래부터 그려져서, 오름차순이면 1등이 맨 위

fig, ax = plt.subplots(figsize=(8, 4.2))
# 모델은 파랑, 기준선은 회색
colors = [BLUE if t == '모델' else GRAY for t in b['종류']]
ax.barh(b['모델'], b['점수'], color=colors, height=0.55)
m = b['종류'] == '모델'
# 교차 검증 평균(점)과 ± 표준편차(가로선): 다른 시험지로 봤을 때 점수가 얼마나 흔들리는지
ax.errorbar(b.loc[m, 'CV Recall@K 평균'], b.loc[m, '모델'], xerr=b.loc[m, 'CV Recall@K 표준편차'],
            fmt='o', color=INK, ms=4, capsize=3, lw=1, label='교차 검증 평균 ± 표준편차')
right = (b['CV Recall@K 평균'] + b['CV Recall@K 표준편차']).fillna(0)   # 오차 막대 오른쪽 끝
for name, v, t, n, r in zip(b['모델'], b['점수'], b['종류'], b['중증 판단 인원'], right):
    note = '' if t == '모델' else (' (무작위 55명 기대값)' if name == '아무것도 안 함' else f' (규칙이 고른 {n}명 기준)')
    ax.text(max(v, r) + 0.015, name, f'{v:.2f}{note}', va='center', fontsize=9, color=INK)
ax.axvline(0.95, color=MUTED, ls='--', lw=1)   # 목표선
ax.text(0.95, len(b) - 0.4, '목표 0.95', ha='right', fontsize=9, color=MUTED)
ax.set_xlim(0, 1.05)
ax.set_xlabel('Recall@55 (Valid 중증 49명 중 상위 55명에 들어온 비율)')
ax.set_title('모델·기준선 비교 (Valid 253명)', color=INK)
ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(0.88, 0), fontsize=9)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig('figures/fig3_scoreboard.png', dpi=150)
print('저장: figures/fig3_scoreboard.png')
