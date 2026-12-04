"""1단계: 논문 부록 엑셀(data/raw)을 한 번만 CSV(data/ktas.csv)로 바꾼다.

하는 일
1) 엑셀 파일을 읽는다 (openpyxl 을 새로 설치하지 않으려고 파이썬 기본 기능으로 직접 읽음)
2) '측불'(측정 불가)이 있었는지 표시하는 열을 만든다
3) '측불', '#NULL!' 같은 글자를 빈칸으로 바꾸고, 숫자 열을 숫자로 바꾼다
4) 통증이 없는 환자의 통증 점수 빈칸을 0으로 채운다
5) 정답 열 severe 를 만든다 (KTAS 1~2 → 1)

여기서는 '규칙'으로만 고친다. 평균·중앙값처럼 데이터에서 계산한 값은 쓰지 않는다.
→ 그래서 Train/Valid/Test 로 나누기 전에 해도 Test 정보가 새지 않는다.
  (계산이 필요한 처리는 prep.py 의 Pipeline 에서 Train 기준으로 한다)
"""
import re                              # 글자 패턴 찾기 (예: 'B12' 에서 'B' 만 뽑기)
import zipfile                         # 압축 파일 열기 (엑셀 .xlsx 는 사실 zip 파일)
import xml.etree.ElementTree as ET     # zip 안의 XML 파일 읽기

import numpy as np                     # 빈칸(np.nan) 표시에 사용
import pandas as pd

RAW = 'data/raw/pone.0216972.s001.xlsx'                                # 원본 데이터 (논문 부록 S1)
NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'     # 엑셀 XML 의 태그 앞에 붙는 이름표


def read_xlsx(path):
    """엑셀 첫 시트를 DataFrame 으로 읽는다 (첫 줄 = 열 이름).

    엑셀 파일 구조
    - xl/sharedStrings.xml : 글자 칸에 들어갈 글자들이 한곳에 모여 있다
    - xl/worksheets/sheet1.xml : 칸마다 값이 있다. 글자 칸에는 글자 대신 sharedStrings 의 '번호'만 있다
    """
    z = zipfile.ZipFile(path)

    # 글자 목록 만들기: shared[0], shared[1], … 순서로 글자가 들어감
    shared = []
    for si in ET.fromstring(z.read('xl/sharedStrings.xml')).iter(NS + 'si'):
        shared.append(''.join(t.text or '' for t in si.iter(NS + 't')))

    # 줄(row) 마다 {열 글자: 값} 사전을 만든다. 예: {'A': '2', 'B': '1', ...}
    rows = []
    for r in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).iter(NS + 'row'):
        row = {}
        for c in r.iter(NS + 'c'):                          # c = 칸 하나
            col = re.match(r'[A-Z]+', c.get('r')).group()   # 칸 주소 'B12' → 열 이름 'B'
            v = c.find(NS + 'v')                            # 칸의 값
            val = None if v is None else v.text
            if c.get('t') == 's' and val is not None:        # t='s' 이면 글자 칸 → 번호를 글자로 바꿈
                val = shared[int(val)]
            row[col] = val
        rows.append(row)

    cols = sorted(rows[0], key=lambda s: (len(s), s))       # 열 순서: A, B, …, Z, AA, AB …
    # 첫 줄(rows[0]) 은 열 이름, 나머지 줄은 데이터
    return pd.DataFrame([[r.get(c) for c in cols] for r in rows[1:]],
                        columns=[rows[0][c] for c in cols])


df = read_xlsx(RAW)
print(f'원본 {df.shape[0]}행 × {df.shape[1]}열')

# 1) '측불'(측정 불가)을 따로 표시해 둔다.
#    혈압을 못 잴 정도면 쇼크 같은 위험 신호일 수 있고, 구급대원도 현장에서 아는 정보다.
vitals = ['SBP', 'DBP', 'HR', 'RR', 'BT', 'Saturation']
#    (df[vitals] == '측불') → 칸마다 True/False, .any(axis=1) → 한 줄에 하나라도 True 면 True
df['vital_unmeasurable'] = (df[vitals] == '측불').any(axis=1).astype(int)

# 2) '측불', '#NULL!' 은 숫자가 아니므로 빈칸(NaN)으로 바꾼다.
df = df.replace({'측불': np.nan, '#NULL!': np.nan})

# 3) 숫자 열을 숫자로 바꾼다. 엑셀에서 읽으면 전부 글자라서 바꿔야 계산할 수 있다.
#    (진단명·주호소는 문장이라 글자 그대로 둔다)
text_cols = ['Chief_complain', 'Diagnosis in ED']
for c in df.columns:
    if c not in text_cols:
        df[c] = pd.to_numeric(df[c])

# 4) 통증이 없는 환자(Pain=0)는 통증 점수가 비어 있다 → 규칙상 0점으로 채운다.
no_pain = (df['Pain'] == 0) & df['NRS_pain'].isna()   # 통증 없음 '그리고' 점수가 빈칸인 환자
df.loc[no_pain, 'NRS_pain'] = 0
print(f'통증 없음 → NRS 0 으로 채움: {no_pain.sum()}명')

# 5) 정답 열: 전문가 KTAS 1~2 이면 중증(1), 3~5 이면 0
df['severe'] = (df['KTAS_expert'] <= 2).astype(int)

df.to_csv('data/ktas.csv', index=False)   # index=False: 줄 번호는 저장하지 않음
print(f'저장 data/ktas.csv  {df.shape[0]}행 × {df.shape[1]}열')
print(f'중증 {df["severe"].sum()}명 ({df["severe"].mean():.3f})')
print(f'측불 있는 환자 {df["vital_unmeasurable"].sum()}명, 그중 중증 비율 {df.loc[df["vital_unmeasurable"] == 1, "severe"].mean():.3f}')
print('남은 결측:', df.isna().sum()[df.isna().sum() > 0].to_dict())
