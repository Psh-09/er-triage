"""공통 도구 상자: 다른 스크립트가 모두 여기서 가져다 쓴다.

이 파일에 있는 것
- TARGET, FEATURES : 맞힐 열(정답)과 보고 맞힐 열(특성) 이름
- load()           : train.csv / valid.csv 를 읽어 (특성 표, 정답) 으로 나눠 줌. test 는 막아 둠
- K, K_RATE, at_k(): 1순위 지표 Recall@K 를 계산하는 도구
- make_preprocessor() : 결측 채우기 + 스케일링 Pipeline
- make_final_model()  : 4차시에 학생이 고른 최종 모델 (XGBoost 깊이 2)

특성을 바꾸고 싶으면 이 파일의 FEATURES 한 곳만 고치면 모든 스크립트에 똑같이 반영된다.
"""
import pandas as pd                                   # 표(DataFrame)를 다루는 라이브러리
import xgboost as xgb                                 # 최종 모델 XGBoost
from sklearn.impute import SimpleImputer              # 빈칸을 채우는 도구
from sklearn.pipeline import Pipeline                 # 여러 단계를 한 줄로 묶는 도구
from sklearn.preprocessing import StandardScaler      # 숫자의 크기(단위)를 맞추는 도구

# ---------------------------------------------------------------
# 1. 정답 열과 특성 열
# ---------------------------------------------------------------
TARGET = 'severe'   # 01_convert.py 에서 만든 정답: KTAS 1~2 이면 1(중증), 아니면 0

# 119 구급대원이 '이송 전 현장에서' 알 수 있는 값만 고른 13개
FEATURES = [
    'Sex', 'Age', 'Injury', 'Mental', 'Pain', 'NRS_pain',   # 성별, 나이, 외상 여부, 의식, 통증 여부, 통증 점수
    'SBP', 'DBP', 'HR', 'RR', 'BT', 'Saturation',           # 혈압(수축기·이완기), 맥박, 호흡수, 체온, 산소포화도
    'vital_unmeasurable',                                   # 활력징후 중 '측불'(측정 불가)이 있었는지 (우리가 만든 열)
]

# 쓰지 않는 열과 그 이유 (코드에서 쓰이지는 않고, 보고서·데이터 카드용 기록)
DROPPED = {
    '정답 누수': ['KTAS_RN', 'Diagnosis in ED', 'Disposition', 'Error_group', 'mistriage',
               'Length of stay_min', 'KTAS_expert'],
    '응급실 안에서만 아는 값': ['Patients number per hour', 'KTAS duration_min'],
    '결정 대상·실제 사용 때 의미 없음': ['Group', 'Arrival mode'],
    '자유 텍스트': ['Chief_complain'],
}


# ---------------------------------------------------------------
# 2. 데이터 불러오기
# ---------------------------------------------------------------
def load(name):
    """'train' 또는 'valid' 를 받아서 (X = 특성 13열 표, y = 정답 한 열) 을 돌려준다.

    'test' 를 넣으면 일부러 오류를 낸다.
    → 실수로라도 Test 를 미리 보지 못하게 막는 안전장치. Test 는 09_final_test.py 에서만 직접 읽는다.
    """
    if name not in ('train', 'valid'):
        raise ValueError('test.csv 는 09_final_test.py 에서만 읽는다 (CLAUDE.md 규칙)')
    df = pd.read_csv(f'data/{name}.csv')    # 예: data/train.csv
    return df[FEATURES], df[TARGET]          # 특성 13열, 정답 1열


# ---------------------------------------------------------------
# 3. 1순위 지표 Recall@K
# ---------------------------------------------------------------
K = 55            # 권역센터가 받을 수 있는 인원 (학생이 정한 예산, CLAUDE.md)
K_RATE = K / 253  # Valid 253명 중 55명 = 약 21.7%.
                  # Train(760명)이나 교차 검증 조각(약 203명)처럼 인원이 다르면 이 비율로 K 를 맞춘다


def at_k(y_true, score, k):
    """위험 점수가 높은 순서로 k명을 뽑았을 때 (재현율, 정밀도) 를 돌려준다.

    y_true : 진짜 정답 (1 = 중증)
    score  : 모델이 준 중증 확률
    예) 중증 49명 중 상위 55명 안에 32명이 들어왔다면 → 재현율 32/49 = 0.653, 정밀도 32/55 = 0.582
    """
    y_true = pd.Series(y_true).reset_index(drop=True)          # 번호를 0, 1, 2, … 로 다시 매김
    # 점수를 큰 순서로 정렬해서 앞에서 k명의 번호를 고른다 (점수가 같으면 원래 순서 유지)
    top = pd.Series(score).reset_index(drop=True).sort_values(ascending=False, kind='stable').index[:k]
    hit = int(y_true.iloc[top].sum())                           # 뽑힌 k명 중 진짜 중증 수
    return hit / y_true.sum(), hit / k                          # (재현율, 정밀도)


# ---------------------------------------------------------------
# 4. 전처리 Pipeline
# ---------------------------------------------------------------
def make_preprocessor():
    """[빈칸 채우기 → 스케일링] 두 단계를 묶은 Pipeline 을 만든다.

    Pipeline 을 쓰는 이유: fit(학습) 을 Train 으로만 하면, 빈칸을 채울 중앙값이나
    스케일링에 쓸 평균·표준편차가 '자동으로 Train 에서만' 계산된다. → Valid·Test 정보가 새지 않음.

    - 중앙값(median): 혈압·산소포화도처럼 한쪽으로 치우친 값이 있어 평균보다 덜 흔들린다.
    - 산소포화도는 절반 이상 비어 있지만 '비어 있음' 표시 열은 만들지 않는다.
      응급실 간호사가 아파 보이는 환자에게만 잰 습관이 들어 있어서, 항상 재는 119 현장과 다르기 때문.
    - StandardScaler: 나이(세)·혈압(mmHg)처럼 단위가 다른 값을 '평균 0, 표준편차 1' 로 맞춘다.
      로지스틱 회귀와 KNN 은 숫자 크기에 영향을 받아서 필요하다. (트리 모델에는 영향 없음)
    """
    return Pipeline([
        ('imp', SimpleImputer(strategy='median')),   # 1단계: 빈칸 → Train 중앙값
        ('sc', StandardScaler()),                    # 2단계: 크기 맞추기
    ])


# ---------------------------------------------------------------
# 5. 최종 모델 (4차시 학생 선택)
# ---------------------------------------------------------------
FINAL_THRESHOLD = 0.25   # 학생이 고른 최종 임계값: 확률 0.25 이상이면 중증 → 권역센터 (비용 최저, 07_threshold.py)


def make_final_model():
    """XGBoost, 트리 깊이 2. 교차 검증 합계에서 중증을 가장 많이 잡았고 과적합이 가장 작았다.

    n_estimators=300  : 트리 300개를 차례로 만든다 (앞 트리가 틀린 걸 다음 트리가 보완)
    learning_rate=0.05: 트리 하나가 고치는 정도. 작을수록 천천히, 조심스럽게 배운다
    max_depth=2       : 트리 하나는 질문을 최대 2번만 한다 → 단순해서 외우기(과적합)가 어렵다
    """
    return Pipeline([
        ('pre', make_preprocessor()),
        ('clf', xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=2,
                                  random_state=42, eval_metric='logloss')),
    ])
