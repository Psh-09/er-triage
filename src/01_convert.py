"""1단계: 논문 부록 엑셀(data/raw)을 한 번만 CSV(data/ktas.csv)로 바꾼다.

- openpyxl 을 새로 설치하지 않으려고, 엑셀 파일(사실은 zip 안의 XML)을 파이썬 기본 기능으로 읽는다.
- 여기서는 '규칙'으로만 고친다. 평균·중앙값처럼 데이터에서 계산한 값은 쓰지 않는다.
  → 분할 전에 해도 Test 정보가 새지 않는다. (계산이 필요한 처리는 prep.py 의 Pipeline 에서 Train 기준으로)
"""
import re
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

RAW = 'data/raw/pone.0216972.s001.xlsx'
NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def read_xlsx(path):
    """엑셀 첫 시트를 DataFrame 으로 읽는다 (첫 줄 = 열 이름)."""
    z = zipfile.ZipFile(path)
    # 글자 칸은 sharedStrings.xml 에 따로 모여 있고, 칸에는 그 번호만 적혀 있다
    shared = []
    for si in ET.fromstring(z.read('xl/sharedStrings.xml')).iter(NS + 'si'):
        shared.append(''.join(t.text or '' for t in si.iter(NS + 't')))

    rows = []
    for r in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).iter(NS + 'row'):
        row = {}
        for c in r.iter(NS + 'c'):
            col = re.match(r'[A-Z]+', c.get('r')).group()   # 'B12' → 'B'
            v = c.find(NS + 'v')
            val = None if v is None else v.text
            if c.get('t') == 's' and val is not None:        # 글자 칸이면 번호 → 글자
                val = shared[int(val)]
            row[col] = val
        rows.append(row)

    cols = sorted(rows[0], key=lambda s: (len(s), s))       # A, B, ..., Z, AA 순서
    return pd.DataFrame([[r.get(c) for c in cols] for r in rows[1:]],
                        columns=[rows[0][c] for c in cols])


df = read_xlsx(RAW)
print(f'원본 {df.shape[0]}행 × {df.shape[1]}열')

# 1) '측불'(측정 불가)을 따로 표시해 둔다.
#    혈압을 못 잴 정도면 쇼크 같은 위험 신호일 수 있고, 구급대원도 현장에서 아는 정보다.
vitals = ['SBP', 'DBP', 'HR', 'RR', 'BT', 'Saturation']
df['vital_unmeasurable'] = (df[vitals] == '측불').any(axis=1).astype(int)

# 2) '측불', '#NULL!' 은 숫자가 아니므로 빈칸(NaN)으로 바꾼다.
df = df.replace({'측불': np.nan, '#NULL!': np.nan})

# 3) 숫자 열을 숫자로 바꾼다. (진단명·주호소는 글자 그대로)
text_cols = ['Chief_complain', 'Diagnosis in ED']
for c in df.columns:
    if c not in text_cols:
        df[c] = pd.to_numeric(df[c])

# 4) 통증이 없는 환자(Pain=0)는 통증 점수가 비어 있다 → 규칙상 0점으로 채운다.
no_pain = (df['Pain'] == 0) & df['NRS_pain'].isna()
df.loc[no_pain, 'NRS_pain'] = 0
print(f'통증 없음 → NRS 0 으로 채움: {no_pain.sum()}명')

# 5) 정답 열: 전문가 KTAS 1~2 이면 중증(1), 3~5 이면 0
df['severe'] = (df['KTAS_expert'] <= 2).astype(int)

df.to_csv('data/ktas.csv', index=False)
print(f'저장 data/ktas.csv  {df.shape[0]}행 × {df.shape[1]}열')
print(f'중증 {df["severe"].sum()}명 ({df["severe"].mean():.3f})')
print(f'측불 있는 환자 {df["vital_unmeasurable"].sum()}명, 그중 중증 비율 {df.loc[df["vital_unmeasurable"] == 1, "severe"].mean():.3f}')
print('남은 결측:', df.isna().sum()[df.isna().sum() > 0].to_dict())
