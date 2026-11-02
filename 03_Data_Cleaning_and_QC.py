#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_Data_Cleaning_and_QC.py

Rigorous four-step quality control pipeline for satellite-in-situ matchups:
1) Physical & spectral boundary constraints
2) Spatial homogeneity filtering (CV <= 0.2, auto-relax to 0.3 if no data)
3) Multivariate anomaly detection (Isolation Forest, contamination=0.05)
4) OWT-based robust regression (K-Means n=4, Huber Regressor, |z| <= 3)

Column-level extreme-value truncation (99.5th percentile) is applied
to the full set of water quality parameters (WT, pH, DO, Cond, CODMn,
NH3_N, TP, TN, Chla, Algal_Density).

Usage:
    python 03_Data_Cleaning_and_QC.py --input ./raw_data.csv --output ./cleaned_data.csv

Requirements:
    pandas, numpy, scikit-learn
"""

import os
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


# ======================== STEP FUNCTIONS ==============================

def load_and_prepare_data(input_path: str):
    """
    Load CSV, rename band columns, clip reflectance to [0,1], fill NaNs with median.
    """
    df = pd.read_csv(input_path, low_memory=False)
    df = df.rename(columns={
        "Blue_mean": "Blue", "Green_mean": "Green", "Red_mean": "Red",
        "NIR_mean": "NIR", "SWIR1_mean": "SWIR1", "SWIR2_mean": "SWIR2"
    })
    bands = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2']
    for col in bands:
        df[col] = df[col].fillna(df[col].median()).clip(0, 1)
    df["Turbidity"] = df["Turbidity"].clip(lower=1e-3, upper=5000)
    return df, bands


def step1_physical_spectral(df: pd.DataFrame, bands: list) -> pd.DataFrame:
    """
    Step 1: Exclude invalid spectra and high-reflectance (Red > 0.5).
    Additional rule: (Turbidity >= 50) OR (Turbidity < 50 AND NIR < Red).
    """
    mask_valid = (df["Turbidity"] > 0) & df[bands].notna().all(axis=1) & \
                 (df[bands] >= 0).all(axis=1) & (df[bands] <= 1).all(axis=1) & \
                 (df["Red"] < 0.5)
    mask_spectral = (df["Turbidity"] >= 50) | ((df["Turbidity"] < 50) & (df["NIR"] < df["Red"]))
    return df[mask_valid & mask_spectral].copy()


def step2_cv_filter(df: pd.DataFrame, threshold: float = 0.2) -> pd.DataFrame:
    """
    Step 2: Spatial homogeneity based on CV across Blue, Green, Red, NIR.
    CV = stdDev / mean (with protection for zero mean).
    If no data remain after threshold, automatically relax to 0.3.
    """
    df_work = df.copy()
    cv_cols = []
    for b in ["Blue", "Green", "Red", "NIR"]:
        mean_col = b
        std_col = f"{b}_stdDev"
        if std_col not in df_work.columns:
            raise ValueError(f"Required column '{std_col}' not found in data.")
        df_work[f"{b}_CV"] = (df_work[std_col] / (df_work[mean_col].replace(0, 1e-6))).clip(0, 1)
        cv_cols.append(f"{b}_CV")

    mask = (df_work[cv_cols] <= threshold).all(axis=1)
    filtered = df_work[mask].copy()

    if len(filtered) == 0 and threshold == 0.2:
        print("WARNING: CV <= 0.2 retains zero samples. Auto-relaxing to 0.3.")
        mask = (df_work[cv_cols] <= 0.3).all(axis=1)
        filtered = df_work[mask].copy()

    return filtered


def step3_isolation_forest(df: pd.DataFrame) -> pd.DataFrame:
    """
    Step 3: Multivariate outlier detection using Isolation Forest
    on [Red, NIR, log10(Turbidity)], contamination=0.05.
    """
    df_work = df.copy()
    df_work["logT"] = np.log10(df_work["Turbidity"].replace(0, 1e-3))
    X_iso = StandardScaler().fit_transform(df_work[["Red", "NIR", "logT"]])
    iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    df_work["iso_label"] = iso.fit_predict(X_iso)
    df_work = df_work[df_work["iso_label"] == 1].copy()
    df_work.drop(columns=["logT", "iso_label"], inplace=True)
    return df_work


def step4_huber_owt(df: pd.DataFrame, bands: list) -> pd.DataFrame:
    """
    Step 4: OWT clustering (K-Means, n=4, on standardized 6 bands),
    then Huber regression within each OWT (Red, NIR vs logT).
    Keep samples with |residual_z| <= 3, using Huber's robust scale (MAD).
    """
    df_work = df.copy()
    df_work["logT"] = np.log10(df_work["Turbidity"].replace(0, 1e-3))

    X_owt = StandardScaler().fit_transform(df_work[bands])
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df_work["OWT"] = kmeans.fit_predict(X_owt)

    df_work["residual_z"] = np.nan
    for c in range(4):
        sub = df_work[df_work["OWT"] == c].dropna(subset=["Red", "NIR", "logT"])
        if len(sub) < 50:
            continue
        Xr = sub[["Red", "NIR"]]
        yr = sub["logT"]
        huber = HuberRegressor()
        huber.fit(Xr, yr)
        preds = huber.predict(Xr)
        df_work.loc[sub.index, "residual_z"] = (yr - preds) / huber.scale_

    df_work = df_work[np.abs(df_work["residual_z"]) <= 3].copy()
    df_work.drop(columns=["logT", "OWT", "residual_z"], inplace=True)
    return df_work


def clean_wq_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Column-level quality control for the full set of water quality parameters:
    - Apply physically plausible bounds
    - Truncate at 99.5th percentile (set to NaN, not delete rows)
    
    Parameters handled: WT, pH, DO, Cond, CODMn, NH3_N, TP, TN, Chla, Algal_Density
    """
    # 完整的水质参数列表（与之前脚本一致）
    wq_params = ['WT', 'pH', 'DO', 'Cond', 'CODMn', 'NH3_N', 'TP', 'TN', 'Chla', 'Algal_Density']
    existing = [p for p in wq_params if p in df.columns]
    df_out = df.copy()

    # 单位映射（用于日志记录）
    unit_map = {
        'WT': 'deg C', 'pH': '-', 'DO': 'mg/L', 'Cond': 'uS/cm',
        'CODMn': 'mg/L', 'NH3_N': 'mg/L', 'TP': 'mg/L', 'TN': 'mg/L',
        'Chla': 'mg/L', 'Algal_Density': 'cells/L'
    }

    # 物理合理范围（与之前脚本一致）
    bounds = {
        'WT': (0, 40),
        'pH': (4, 10),
        'DO': (0.1, 20),
        'Cond': (10, 5000),
        'CODMn': (0.1, 100),
        'NH3_N': (0.01, 50),
        'TP': (0.005, 10),
        'TN': (0.05, 50),
        'Chla': (0.001, 0.5),
        'Algal_Density': (1e4, 1e9)
    }

    # WQ_Class 处理（如果存在）
    if 'WQ_Class' in df_out.columns:
        valid_classes = ['I', 'II', 'III', 'IV', 'V', '劣V']
        df_out['WQ_Class'] = df_out['WQ_Class'].astype(str).str.strip().str.upper()
        df_out['WQ_Class'] = df_out['WQ_Class'].replace(
            {'VI': '劣V', 'Ⅵ': '劣V', 'Ⅰ': 'I', 'Ⅱ': 'II', 'Ⅲ': 'III', 'Ⅳ': 'IV', 'Ⅴ': 'V'})
        df_out.loc[~df_out['WQ_Class'].isin(valid_classes), 'WQ_Class'] = np.nan

    # 逐参数清洗
    for p in existing:
        initial_valid = df_out[p].notna().sum()
        vmin, vmax = bounds.get(p, (1e-4, 1e5))
        
        # 边界截断
        out_of_bounds = (df_out[p] < vmin) | (df_out[p] > vmax)
        df_out.loc[out_of_bounds, p] = np.nan
        
        # 99.5th 百分位截断
        if df_out[p].notna().sum() > 100:
            p995 = df_out[p].quantile(0.995)
            if p995 > vmax:
                p995 = vmax
            df_out.loc[df_out[p] > p995, p] = np.nan
        
        final_valid = df_out[p].notna().sum()
        removed = initial_valid - final_valid
        if removed > 0:
            print(f"    {p}: removed {removed} outliers ({100*removed/initial_valid:.1f}%)")

    return df_out


# ======================== MAIN PIPELINE ===============================

def main():
    parser = argparse.ArgumentParser(
        description="Data cleaning and QC for satellite-in-situ matchups."
    )
    parser.add_argument('--input', type=str, required=True,
                        help='Path to raw CSV file (e.g., LS_1day_all.csv)')
    parser.add_argument('--output', type=str, default='./cleaned_data.csv',
                        help='Path to save cleaned CSV file')
    args = parser.parse_args()

    # Ensure output directory exists
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print("Loading data...")
    df, bands = load_and_prepare_data(args.input)
    n0 = len(df)
    print(f"Initial rows: {n0}")

    print("Step 1: Physical & spectral constraints...")
    df1 = step1_physical_spectral(df, bands)
    print(f"  Retained: {len(df1)} (removed {n0 - len(df1)})")

    print("Step 2: Spatial homogeneity (CV filter)...")
    df2 = step2_cv_filter(df1, threshold=0.2)
    print(f"  Retained: {len(df2)} (removed {len(df1) - len(df2)})")

    print("Step 3: Isolation Forest...")
    df3 = step3_isolation_forest(df2)
    print(f"  Retained: {len(df3)} (removed {len(df2) - len(df3)})")

    print("Step 4: OWT + Huber regression...")
    df4 = step4_huber_owt(df3, bands)
    print(f"  Retained: {len(df4)} (removed {len(df3) - len(df4)})")

    print("Column-level WQ cleaning (all 10 parameters)...")
    d_final = clean_wq_columns(df4)
    print(f"Final cleaned rows: {len(d_final)}")

    # Save cleaned data
    d_final.to_csv(args.output, index=False)
    print(f"Cleaned data saved to: {args.output}")

    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()