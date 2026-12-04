"""공통 전처리: 특성 목록, 데이터 불러오기, Pipeline.

다른 스크립트는 여기서 FEATURES, load(), make_preprocessor() 를 가져다 쓴다.
특성을 바꾸고 싶으면 이 파일 한 곳만 고치면 된다.
"""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = 'severe'

# 119 구급대원이 현장에서 알 수 있는 값만 (CLAUDE.md 의 12개 + 측불 표시)
FEATURES = [
    'Sex', 'Age', 'Injury', 'Mental', 'Pain', 'NRS_pain',
    'SBP', 'DBP', 'HR', 'RR', 'BT', 'Saturation',
    'vital_unmeasurable',
]

# 쓰지 않는 열과 이유 (데이터 카드·보고서용 기록)
DROPPED = {
    '정답 누수': ['KTAS_RN', 'Diagnosis in ED', 'Disposition', 'Error_group', 'mistriage',
               'Length of stay_min', 'KTAS_expert'],
    '응급실 안에서만 아는 값': ['Patients number per hour', 'KTAS duration_min'],
    '결정 대상·실제 사용 때 의미 없음': ['Group', 'Arrival mode'],
    '자유 텍스트': ['Chief_complain'],
}


def load(name):
    """train 또는 valid 를 읽어 (X, y) 로 돌려준다. test 는 일부러 막아 둔다."""
    if name not in ('train', 'valid'):
        raise ValueError('test.csv 는 09_final_test.py 에서만 읽는다 (CLAUDE.md 규칙)')
    df = pd.read_csv(f'data/{name}.csv')
    return df[FEATURES], df[TARGET]


K = 55          # 권역센터가 받을 수 있는 인원 (CLAUDE.md)
K_RATE = K / 253  # Valid 253명 중 55명 = 약 21.7%. 인원이 다른 묶음(교차 검증 등)에는 이 비율로 K 를 맞춘다


def at_k(y_true, score, k):
    """위험 점수가 높은 순서로 k명을 뽑았을 때 (재현율, 정밀도)."""
    y_true = pd.Series(y_true).reset_index(drop=True)
    top = pd.Series(score).reset_index(drop=True).sort_values(ascending=False, kind='stable').index[:k]
    hit = int(y_true.iloc[top].sum())   # 뽑힌 k명 중 진짜 중증
    return hit / y_true.sum(), hit / k


def make_preprocessor():
    """결측 채우기 → 스케일링. fit 은 Train 으로만 하므로 기준값(중앙값·평균·표준편차)이 Train 에서만 나온다.

    - 중앙값: 혈압·산소포화도처럼 한쪽으로 치우친 값이 있어 평균보다 덜 흔들린다.
    - 산소포화도는 절반 이상 비어 있다. '비어 있음' 표시 열은 만들지 않는다.
      응급실 간호사가 아픈 환자에게만 잰 습관이 들어 있어서, 119 현장(항상 측정)과 다르기 때문.
    """
    return Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('sc', StandardScaler()),
    ])
