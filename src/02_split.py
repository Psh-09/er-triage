"""2단계: data/ktas.csv 를 Train / Valid / Test = 60 / 20 / 20 으로 나눈다.

- Train(760명) : 모델이 보고 배우는 문제집
- Valid(253명) : 모델끼리 비교하고 임계값을 정하는 모의고사
- Test (254명) : 마지막에 딱 한 번 보는 수능. 09_final_test.py 말고는 아무도 읽지 않는다.

stratify(층화): 세 묶음 모두 중증 비율(약 19%)이 같도록 나눈다.
중증이 적어서, 그냥 섞어 나누면 한쪽에 몰려 채점이 흔들릴 수 있다.
"""
import pandas as pd
from sklearn.model_selection import train_test_split   # 데이터를 무작위로 두 묶음으로 자르는 도구

df = pd.read_csv('data/ktas.csv')

# 한 번에 세 묶음으로 못 자르므로 두 번 자른다.
# ① 전체 → Train 60% / 나머지 40%
train, temp = train_test_split(df, test_size=0.4, stratify=df['severe'], random_state=42)
# ② 나머지 40% → 반씩 Valid 20% / Test 20%
valid, test = train_test_split(temp, test_size=0.5, stratify=temp['severe'], random_state=42)
# random_state=42: 무작위로 섞는 방식을 고정 → 누가 몇 번 돌려도 똑같이 나뉜다 (재현성)

for name, part in [('train', train), ('valid', valid), ('test', test)]:
    part.to_csv(f'data/{name}.csv', index=False)
    print(f'{name:6s} {len(part):4d}명  중증 {part["severe"].sum():3d}명  비율 {part["severe"].mean():.3f}')
