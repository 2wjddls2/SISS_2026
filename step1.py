import sys
import pandas as pd
import numpy as np

def main(csv_path):
    print(f"[1] 파일 로드: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"    -> shape: {df.shape}")

    print("\n[2] 컬럼 목록 및 타입")
    print(df.dtypes)

    # 컬럼 자동 분류: object(문자열) vs 수치형
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print(f"\n    문자열(ID/URL 원문 후보) 컬럼 ({len(obj_cols)}개): {obj_cols}")
    print(f"    수치형(특성 후보) 컬럼 ({len(num_cols)}개): {num_cols}")

    # 라벨 컬럼 추정 (이름에 label/type/class 등이 들어간 컬럼)
    label_candidates = [c for c in df.columns if c.lower() in
                         ("label", "type", "class", "target", "category", "url_type")]
    print(f"\n[3] 라벨 컬럼 추정: {label_candidates}")

    if label_candidates:
        label_col = label_candidates[0]
        print(f"\n[4] 라벨 분포 ({label_col})")
        print(df[label_col].value_counts())
        print(df[label_col].value_counts(normalize=True).round(4) * 100)
    else:
        print("\n[4] 라벨 컬럼을 자동으로 찾지 못했습니다. 컬럼 목록을 확인 후 직접 지정해주세요.")

    print("\n[5] 결측치 확인 (상위 20개 컬럼)")
    na_counts = df.isna().sum().sort_values(ascending=False)
    print(na_counts[na_counts > 0].head(20) if (na_counts > 0).any() else "결측치 없음")

    print(f"\n[6] 중복 행 개수: {df.duplicated().sum()}")

    print("\n[7] 수치형 특성 기초 통계 (평균/표준편차/최소/최대)")
    if num_cols:
        desc = df[num_cols].describe().T[["mean", "std", "min", "max"]]
        pd.set_option("display.max_rows", None)
        print(desc)

    print("\n[8] 이상치 힌트: std가 매우 큰 컬럼 상위 10개 (스케일 차이 확인용 -> 정규화 필요성 판단)")
    if num_cols:
        std_sorted = df[num_cols].std().sort_values(ascending=False)
        print(std_sorted.head(10))

    print("\n완료. 위 출력을 보고 2단계(라벨 변환/전처리)로 진행하세요.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("사용법: python step1_eda.py /path/to/dataset.csv")
        sys.exit(1)
    main(sys.argv[1])