"""4단계: 기준선 2개를 Valid 로 채점한다.

1) 아무것도 안 함: 아무도 권역센터로 보내지 않음 (전원 경증 처리).
   Recall@55 칸에는 '무작위로 55명을 뽑았을 때의 기대값'을 적는다 → 모델이 운보다 나은지 보는 기준.
2) 사람 규칙: 학생이 직접 정한 규칙 (가·나·다 중 하나라도 해당하면 중증).
   빈칸(측정 안 함)인 값은 조건을 만족하지 않는 것으로 본다. (예: 산소포화도를 안 쟀으면 '92 미만'이 아님)
"""
import os

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from prep import K

valid = pd.read_csv('data/valid.csv')   # 기준선은 학습이 없으니 Valid 만 읽어서 바로 채점
y = valid['severe']                     # 정답


def human_rule(d):
    """학생이 정한 규칙. 1 = 중증으로 판단."""
    # 각 줄은 환자마다 True/False 가 들어간 열이 된다.  | 는 '또는', & 는 '그리고'
    shock_index = d['HR'] / d['SBP']                     # 심박수 ÷ 수축기 혈압 (쇼크 지수)
    # 가. KTAS 1차 고려사항: 의식 저하, 저산소, 저혈압
    ga = (d['Mental'] >= 2) | (d['Saturation'] < 92) | (d['SBP'] < 90)
    # 나. 혈역학 장애: 쇼크 지수, 너무 빠르거나 느린 맥박·호흡
    na = (shock_index >= 1.0) | (d['HR'] >= 131) | (d['HR'] <= 40) | (d['RR'] >= 25) | (d['RR'] <= 8)
    # 다. 고령 + 경미한 이상
    da = (d['Age'] >= 65) & ((d['SBP'] < 110) | (d['HR'] >= 110) | (d['Saturation'] < 95))
    # 가·나·다 중 하나라도 True 면 1(중증). 조건별 결과도 같이 돌려줘서 몇 명이 걸렸는지 본다
    return (ga | na | da).astype(int), ga, na, da


rows = []   # 순위표에 넣을 줄을 하나씩 모으는 목록

# ---------- 1) 아무것도 안 함 ----------
p0 = pd.Series(0, index=y.index)   # 모든 환자를 0(경증)으로 판단
rows.append({
    '모델': '아무것도 안 함', '종류': '기준선',
    '정밀도': None, '재현율': recall_score(y, p0), 'F1': f1_score(y, p0, zero_division=0), 'AUC': 0.5,
    'Recall@55': K / len(y), 'Precision@55': y.mean(),   # 무작위 55명의 기대값
    '중증 판단 인원': 0,
})

# ---------- 2) 사람 규칙 ----------
p1, ga, na, da = human_rule(valid)   # p1: 규칙의 판단 (1 = 중증)
n_flag = int(p1.sum())
rows.append({
    '모델': '사람 규칙', '종류': '기준선',
    '정밀도': precision_score(y, p1), '재현율': recall_score(y, p1), 'F1': f1_score(y, p1), 'AUC': None,
    # 규칙은 순위가 없어 55명을 고를 수 없다 → 규칙이 고른 인원 그대로의 재현율·정밀도를 적고, 인원을 따로 표시
    'Recall@55': None, 'Precision@55': None,
    '중증 판단 인원': n_flag,
})
print(f'사람 규칙: {n_flag}명을 중증으로 판단 (K={K}명과 비교)')
for name, part in [('가', ga), ('나', na), ('다', da)]:
    print(f'  조건 {name}: {int(part.sum()):3d}명 해당, 그중 진짜 중증 {int(y[part].sum())}명')
print(f'  잡은 중증 {int(y[p1 == 1].sum())} / {int(y.sum())}명')

# 부분 집단에서 규칙이 중증을 몇 명 잡았나 (Arrival mode 2 = 119 이송, Mental 1 = 의식 명료)
for label, m in [('119 이송', valid['Arrival mode'] == 2), ('의식 명료', valid['Mental'] == 1)]:
    print(f'  [{label}] 중증 {int(y[m].sum())}명 중 {int(y[m & (p1 == 1)].sum())}명 잡음')

os.makedirs('results', exist_ok=True)   # results 폴더가 없으면 만든다
pd.DataFrame(rows).to_csv('results/baseline.csv', index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
