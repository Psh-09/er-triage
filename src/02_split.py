"""2단계: data/ktas.csv 를 Train / Valid / Test = 60 / 20 / 20 으로 나눈다.

- stratify: 세 묶음 모두 중증 비율(약 19%)이 같도록 나눈다. 중증이 적어서 한쪽에 몰리면 채점이 흔들린다.
- 나눈 뒤에는 test.csv 를 09_final_test.py 말고는 아무도 읽지 않는다.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('data/ktas.csv')

# 먼저 Train 60% 와 나머지 40% 로 자르고, 나머지를 반씩 Valid 와 Test 로
train, temp = train_test_split(df, test_size=0.4, stratify=df['severe'], random_state=42)
valid, test = train_test_split(temp, test_size=0.5, stratify=temp['severe'], random_state=42)

for name, part in [('train', train), ('valid', valid), ('test', test)]:
    part.to_csv(f'data/{name}.csv', index=False)
    print(f'{name:6s} {len(part):4d}명  중증 {part["severe"].sum():3d}명  비율 {part["severe"].mean():.3f}')
