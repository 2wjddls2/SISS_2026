"""
2단계: 라벨 변환 및 전처리
Malicious URL Detection Dataset (Enhanced 2026)

- 라벨: benign(정상)=0, defacement/phishing/malware(악성)=1 로 통합
- ID성/원문 URL 컬럼 제외, 수치형 특성만 사용
- StandardScaler로 정규화
- Train/Val = 8:2 split (stratify)

사용법:
    python step2_preprocess.py /path/to/dataset.csv --label-col label --out-dir ./processed
"""
import sys
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

BENIGN_TOKENS = {"benign", "normal", "0", "legitimate", "good"}

def to_binary_label(series: pd.Series) -> pd.Series:
    """원본 라벨(문자열 또는 숫자)을 0=정상/1=악성으로 변환."""
    def map_val(v):
        s = str(v).strip().lower()
        if s in BENIGN_TOKENS:
            return 0
        return 1  # defacement, phishing, malware, 기타 악성 범주 전부 1
    return series.apply(map_val)

def main(args):
    print(f"[1] 파일 로드: {args.csv_path}")
    df = pd.read_csv(args.csv_path)
    print(f"    -> shape: {df.shape}")

    # --- 라벨 컬럼 확인 ---
    label_col = args.label_col
    if label_col not in df.columns:
        candidates = [c for c in df.columns if c.lower() in
                      ("label", "type", "class", "target", "category", "url_type")]
        if not candidates:
            raise ValueError(f"라벨 컬럼 '{label_col}'을 찾을 수 없고, 자동 추정도 실패했습니다. "
                              f"--label-col 옵션으로 정확한 컬럼명을 지정하세요. 현재 컬럼: {list(df.columns)}")
        label_col = candidates[0]
        print(f"    -> --label-col 미지정/불일치. 자동 추정된 라벨 컬럼 사용: '{label_col}'")

    print(f"\n[2] 원본 라벨 분포 ({label_col})")
    print(df[label_col].value_counts())

    df["binary_label"] = to_binary_label(df[label_col])
    print("\n[3] 이진 라벨 변환 결과 (0=정상, 1=악성)")
    print(df["binary_label"].value_counts())
    print(df["binary_label"].value_counts(normalize=True).round(4) * 100)

    # --- 특성 선별: 수치형만, 라벨/원문URL 등 제외 ---
    exclude_cols = {label_col, "binary_label"}
    # URL 원문/문자열 컬럼 및 명백한 ID 컬럼 제외
    url_like_cols = [c for c in df.columns if c.lower() in
                     ("url", "domain", "hostname", "full_url", "id", "index")]
    exclude_cols.update(url_like_cols)

    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                    if c not in exclude_cols]
    print(f"\n[4] 선별된 수치형 특성 개수: {len(feature_cols)}")
    print(feature_cols)

    if args.drop_url_cols:
        # 사용자가 명시적으로 추가 제외할 컬럼 지정 가능
        extra = [c.strip() for c in args.drop_url_cols.split(",") if c.strip()]
        feature_cols = [c for c in feature_cols if c not in extra]
        print(f"    -> 추가 제외 후 특성 개수: {len(feature_cols)}")

    # --- 결측치 처리: 간단히 median 대치 (필요시 조정) ---
    n_na_before = df[feature_cols].isna().sum().sum()
    if n_na_before > 0:
        print(f"\n[5] 결측치 {n_na_before}건 발견 -> 컬럼별 median으로 대치")
        df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    else:
        print("\n[5] 결측치 없음")

    # --- 중복 제거 ---
    before = len(df)
    df = df.drop_duplicates(subset=feature_cols + ["binary_label"])
    print(f"\n[6] 중복 제거: {before} -> {len(df)}")

    X = df[feature_cols].values
    y = df["binary_label"].values

    # --- Train/Val split (8:2, stratify) ---
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n[7] Train/Val split -> train: {X_train.shape}, val: {X_val.shape}")

    # --- 정규화 (StandardScaler, train 기준으로 fit) ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    print("\n[8] StandardScaler 적용 완료 (train 기준 fit)")

    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, "X_train.npy"), X_train_scaled)
    np.save(os.path.join(args.out_dir, "X_val.npy"), X_val_scaled)
    np.save(os.path.join(args.out_dir, "y_train.npy"), y_train)
    np.save(os.path.join(args.out_dir, "y_val.npy"), y_val)
    joblib.dump(scaler, os.path.join(args.out_dir, "scaler.joblib"))
    with open(os.path.join(args.out_dir, "feature_cols.txt"), "w") as f:
        f.write("\n".join(feature_cols))

    print(f"\n완료. 결과 저장 위치: {args.out_dir}")
    print("  - X_train.npy / X_val.npy / y_train.npy / y_val.npy")
    print("  - scaler.joblib (역변환/신규데이터 변환용)")
    print("  - feature_cols.txt (사용된 특성 컬럼 목록)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--out-dir", default="./processed")
    parser.add_argument("--drop-url-cols", default="",
                         help="추가로 제외할 컬럼명 콤마 구분 (예: some_id_col,other_col)")
    args = parser.parse_args()
    main(args)