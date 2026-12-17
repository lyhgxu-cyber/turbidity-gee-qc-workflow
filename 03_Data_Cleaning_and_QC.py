"""
03_Data_Cleaning_and_QC.py
Quality control pipeline for the riverine water-quality match-up dataset.

Input : ../data/LS_1day_all.csv
Output: ../data/LS_final_v1.csv              (quality-controlled dataset)
        ../output/Table_S1_Row_QC.csv         (row-level retention log)
        ../output/Table_S2_Column_QC.csv      (parameter-level retention log)
        ../figures/Fig_S1_*.png, Fig_S2_*.png, Fig_S3_*.png, Fig_S4_*.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
from matplotlib.ticker import FuncFormatter

# ==========================================
# Paths
# ==========================================
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_IN      = os.path.join(BASE_DIR, '..', 'data', 'LS_1day_all.csv')
CSV_OUT_DIR  = os.path.join(BASE_DIR, '..', 'data')
SI_DIR       = os.path.join(BASE_DIR, '..', 'figures')
TABLE_DIR    = os.path.join(BASE_DIR, '..', 'output')
os.makedirs(CSV_OUT_DIR, exist_ok=True)
os.makedirs(SI_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

# ==========================================
# Global plotting style
# ==========================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 18,
    "axes.linewidth": 1.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.dpi": 600,
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
})

row_log = []
col_log = []

def log_row_step(step, rule, n0, n_rm, n_rt):
    row_log.append({
        "Step": step, "Rule": rule,
        "Initial_rows": n0, "Removed_rows": n_rm,
        "Retained_rows": n_rt,
        "Retention_%": round(100 * n_rt / n0, 2),
    })

# ==========================================
# Load
# ==========================================
print("Loading data...")
df = pd.read_csv(DATA_IN)
df = df.rename(columns={
    "Blue_mean": "Blue", "Green_mean": "Green", "Red_mean": "Red",
    "NIR_mean": "NIR", "SWIR1_mean": "SWIR1", "SWIR2_mean": "SWIR2",
})
bands = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2']

n0 = len(df)
for col in bands:
    df[col] = df[col].fillna(df[col].median()).clip(0, 1)
df["Turbidity"] = df["Turbidity"].clip(lower=1e-3, upper=5000)

# ==========================================
# Step 1-4: optical QC
# ==========================================
mask_valid = (df["Turbidity"] > 0) & df[bands].notna().all(axis=1) & \
             (df[bands] >= 0).all(axis=1) & (df[bands] <= 1).all(axis=1) & \
             (df["Red"] < 0.5)
mask_spectral = (df["Turbidity"] >= 50) | ((df["Turbidity"] < 50) & (df["NIR"] < df["Red"]))
df1 = df[mask_valid & mask_spectral].copy()
log_row_step("Step1", "Physical (Red<0.5) + Spectral", n0, n0 - len(df1), len(df1))

cv_cols = []
for b in ["Blue", "Green", "Red", "NIR"]:
    df1[f"{b}_CV"] = (df1[f"{b}_stdDev"] / (df1[b].replace(0, 1e-6))).clip(0, 1)
    cv_cols.append(f"{b}_CV")
mask_cv = (df1[cv_cols] <= 0.2).all(axis=1)
df2 = df1[mask_cv].copy()
log_row_step("Step2", "CV <= 0.2", len(df1), len(df1) - len(df2), len(df2))

df2["logT"] = np.log10(df2["Turbidity"].replace(0, 1e-3))
X_iso = StandardScaler().fit_transform(df2[["Red", "NIR", "logT"]])
df2["iso_label"] = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1).fit_predict(X_iso)
df3 = df2[df2["iso_label"] == 1].copy()
log_row_step("Step3", "Isolation Forest (5%)", len(df2), len(df2) - len(df3), len(df3))

X_owt = StandardScaler().fit_transform(df3[bands])
df3["OWT"] = KMeans(n_clusters=4, random_state=42).fit_predict(X_owt)
df3["residual_z"] = np.nan
for c in range(4):
    sub = df3[df3["OWT"] == c].dropna(subset=["Red", "NIR", "logT"])
    if len(sub) < 50:
        continue
    Xr = sub[["Red", "NIR"]]
    yr = sub["logT"]
    huber = HuberRegressor().fit(Xr, yr)
    preds = huber.predict(Xr)
    df3.loc[sub.index, "residual_z"] = (yr - preds) / huber.scale_
df4 = df3[np.abs(df3["residual_z"]) <= 3].copy()
log_row_step("Step4", "Huber |z| <= 3", len(df3), len(df3) - len(df4), len(df4))

# ==========================================
# Step 5: column-level chemical QC
# ==========================================
wq_params = ['WT', 'pH', 'DO', 'Cond', 'CODMn', 'NH3_N', 'TP', 'TN', 'Chla', 'Algal_Density']
existing_wq = [p for p in wq_params if p in df4.columns]
d5 = df4.copy()

if 'WQ_Class' in d5.columns:
    valid_classes = ['I', 'II', 'III', 'IV', 'V', '劣V']
    d5['WQ_Class'] = d5['WQ_Class'].astype(str).str.strip().str.upper()
    d5['WQ_Class'] = d5['WQ_Class'].replace(
        {'VI': '劣V', 'Ⅵ': '劣V', 'Ⅰ': 'I', 'Ⅱ': 'II', 'Ⅲ': 'III', 'Ⅳ': 'IV', 'Ⅴ': 'V'})
    d5.loc[~d5['WQ_Class'].isin(valid_classes), 'WQ_Class'] = np.nan

unit_map = {
    'WT': 'deg C', 'pH': '-', 'DO': 'mg/L', 'Cond': 'uS/cm',
    'CODMn': 'mg/L', 'NH3_N': 'mg/L', 'TP': 'mg/L', 'TN': 'mg/L',
    'Chla': 'mg/L', 'Algal_Density': 'cells/L',
}
bounds = {
    'WT': (0, 40), 'pH': (4, 10), 'DO': (0.1, 20), 'Cond': (10, 5000),
    'CODMn': (0.1, 100), 'NH3_N': (0.01, 50), 'TP': (0.005, 10),
    'TN': (0.05, 50), 'Chla': (0.001, 0.5), 'Algal_Density': (1e4, 1e9),
}

col_log = []
for p in existing_wq:
    initial_valid = d5[p].notna().sum()
    vmin, vmax = bounds.get(p, (1e-4, 1e5))
    out_of_bounds = (d5[p] < vmin) | (d5[p] > vmax)
    d5.loc[out_of_bounds, p] = np.nan
    if d5[p].notna().sum() > 100:
        p995 = d5[p].quantile(0.995)
        if p995 > vmax:
            p995 = vmax
        d5.loc[d5[p] > p995, p] = np.nan
    final_valid = d5[p].notna().sum()
    col_log.append({
        "Parameter": p, "Unit": unit_map.get(p, ''),
        "Initial_valid": initial_valid, "Retained_valid": final_valid,
        "Removed_invalid": initial_valid - final_valid,
        "Retention_%": round(100 * final_valid / initial_valid, 2),
    })

d_final = d5.copy()

# ==========================================
# Save
# ==========================================
pd.DataFrame(row_log).to_csv(os.path.join(TABLE_DIR, 'Table_S1_Row_QC.csv'), index=False)
pd.DataFrame(col_log).to_csv(os.path.join(TABLE_DIR, 'Table_S2_Column_QC.csv'), index=False, encoding='utf-8-sig')
d_final.to_csv(os.path.join(CSV_OUT_DIR, 'LS_final_v1.csv'), index=False)
print(f"Final cleaned CSV saved. Total rows: {len(d_final)}")

# ==========================================
# SI figures
# ==========================================
print("Generating figures...")

# ---------- Fig. S1 — time offset and spatial distribution ----------
fig_s1, axes_s1 = plt.subplots(1, 2, figsize=(14, 5))

sat_utc = pd.to_datetime(df["Satellite_Date"], errors='coerce')
date_bj = pd.to_datetime(df["Date"], errors='coerce')
time_diff_hours = (sat_utc + pd.Timedelta(hours=8) - date_bj).dt.total_seconds() / 3600
time_diff_hours = time_diff_hours.dropna()

n, bins, patches = axes_s1[0].hist(time_diff_hours, bins=24,
                                    color='steelblue', edgecolor='white',
                                    linewidth=0.4, alpha=0.85, zorder=2)
axes_s1[0].set_xlabel('Time Difference (hours)', fontsize=18)
axes_s1[0].set_ylabel('Count', fontsize=18)
axes_s1[0].spines['top'].set_visible(False)
axes_s1[0].spines['right'].set_visible(False)
axes_s1[0].set_ylim(0, max(n) * 1.05)
axes_s1[0].tick_params(axis='both', length=5, pad=4, labelsize=16)
axes_s1[0].grid(axis='y', color='#E0E0E0', linestyle='--', linewidth=0.4, zorder=0)

def format_k(x, pos):
    if x == 0:
        return '0'
    return f'{x/1000:.0f}k' if x >= 1000 else f'{int(x)}'
axes_s1[0].yaxis.set_major_formatter(FuncFormatter(format_k))

if "Longitude" in d_final.columns and "Latitude" in d_final.columns:
    sc = axes_s1[1].scatter(d_final["Longitude"], d_final["Latitude"],
                            c=np.log10(d_final["Turbidity"]), cmap="viridis",
                            s=3, alpha=0.6, vmin=0, vmax=3)
    cb = plt.colorbar(sc, ax=axes_s1[1], fraction=0.046, pad=0.02)
    cb.set_label(r"$\log_{10}(\text{Turbidity})$", size=16)
    cb.ax.tick_params(labelsize=14)
axes_s1[1].set_xlabel("Longitude", fontsize=18)
axes_s1[1].set_ylabel("Latitude", fontsize=18)
axes_s1[1].tick_params(axis='both', labelsize=16)
axes_s1[1].spines['top'].set_visible(False)
axes_s1[1].spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(SI_DIR, 'Fig_S1_TimeDiff_Space.png'), dpi=600,
            bbox_inches='tight', facecolor='white')
plt.close()

# ---------- Fig. S2 — CV ECDF ----------
fig_s2, axes_s2 = plt.subplots(2, 2, figsize=(12, 10))
for i, (ax, b) in enumerate(zip(axes_s2.flatten(), ["Blue", "Green", "Red", "NIR"])):
    sns.ecdfplot(data=df1, x=f"{b}_CV", ax=ax, label="Before", color="gray", linestyle="--", linewidth=2)
    sns.ecdfplot(data=df2, x=f"{b}_CV", ax=ax, label="After", color="darkred", linewidth=2.5, linestyle="-")
    ax.set_xlim(0, 0.5)
    ax.axvline(0.2, color='black', linestyle=':', linewidth=1.5, label="Threshold")
    ax.set_xlabel(f"{b} CV", fontsize=18)
    ax.set_ylabel("Cumulative Probability", fontsize=18)
    ax.tick_params(axis='both', labelsize=16)
    ax.tick_params(axis='x', rotation=45)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if i == 0:
        ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1, 0),
                  fontsize=16, handletextpad=0.2, borderpad=0.2)
plt.subplots_adjust(wspace=0.25, hspace=0.2)
plt.tight_layout()
plt.savefig(os.path.join(SI_DIR, 'Fig_S2_CV.png'), dpi=600,
            bbox_inches='tight', facecolor='white')
plt.close()

# ---------- Fig. S3 — Isolation Forest outliers ----------
fig_s3, axes_s3 = plt.subplots(1, 2, figsize=(12, 5))
plt.subplots_adjust(wspace=0.18, left=0.08, right=0.92, bottom=0.12, top=0.93)

ax_left = axes_s3[0]
inliers = df2[df2["iso_label"] == 1]
outliers = df2[df2["iso_label"] == -1]
if len(inliers) > 0:
    hb = ax_left.hexbin(inliers["Red"], inliers["logT"],
                        gridsize=60, cmap="Blues", bins='log', mincnt=1,
                        linewidths=0.2)
if len(outliers) > 0:
    ax_left.scatter(outliers["Red"], outliers["logT"],
                    facecolors='none', edgecolors='#d62728',
                    s=10, alpha=0.5, linewidth=0.8, zorder=3)
ax_left.set_xlim(0, 0.5)
ax_left.set_xticks(np.linspace(0, 0.5, 6))
y_min, y_max = ax_left.get_ylim()
ax_left.set_ylim(y_min, y_max * 1.08)
ax_left.set_xlabel("Red Reflectance", fontsize=18, labelpad=4)
ax_left.set_ylabel(r"$\log_{10}(\text{Turbidity})$ [NTU]", fontsize=18, labelpad=-6)
ax_left.tick_params(axis='both', labelsize=16)
ax_left.spines['top'].set_visible(False)
ax_left.spines['right'].set_visible(False)

blue_dot = Line2D([0], [0], marker='o', color='w',
                  markerfacecolor=to_rgba('steelblue', 0.85), markersize=10, label="Retained")
red_dot = Line2D([0], [0], marker='o', color='w',
                 markerfacecolor='none', markeredgecolor='#d62728',
                 markeredgewidth=1.0, markersize=8, label="IF Outliers")
ax_left.legend(handles=[blue_dot, red_dot],
               loc='lower center', bbox_to_anchor=(0.5, 0.86),
               ncol=2, frameon=False,
               columnspacing=0.4, handletextpad=-0.4, borderpad=0.1,
               prop={'size': 16, 'family': 'Times New Roman'})

ax_right = axes_s3[1]
if len(d_final) > 0:
    hb_right = ax_right.hexbin(d_final["Red"], d_final["logT"],
                               gridsize=60, cmap="Blues", bins='log', mincnt=1,
                               linewidths=0.2)
    ax_right.set_xlim(0, 0.5)
    ax_right.set_xticks(np.linspace(0, 0.5, 6))
    ax_right.set_xlabel("Red Reflectance", fontsize=18, labelpad=4)
    ax_right.set_ylabel(r"$\log_{10}(\text{Turbidity})$ [NTU]", fontsize=18, labelpad=0.4)
    ax_right.tick_params(axis='both', labelsize=16)
    ax_right.spines['top'].set_visible(False)
    ax_right.spines['right'].set_visible(False)
    cb = plt.colorbar(hb_right, ax=ax_right, fraction=0.046, pad=0.02)
    cb.outline.set_linewidth(1.0)
    cb.set_label(r"$\log_{10}(\text{Density Counts})$", size=16)
    cb.ax.tick_params(labelsize=14, direction='out')

plt.savefig(os.path.join(SI_DIR, 'Fig_S3_IF_Hexbin.png'), dpi=600,
            bbox_inches='tight', pad_inches=0.05, facecolor='white')
plt.close()

# ---------- Fig. S4 — three biochemical targets KDE ----------
targets_s4 = [
    ('TN',    'TN',                 'df4'),
    ('TP',    'TP',                 'df4'),
    ('CODMn', r'COD$_{\mathrm{Mn}}$', 'df4'),
]

fig_wq, axes_wq = plt.subplots(1, 3, figsize=(12, 4))

for i, (col, display, raw_src) in enumerate(targets_s4):
    ax = axes_wq[i]
    raw_vals = df4[col].dropna()
    clean_vals = d_final[col].dropna()
    raw_vals = raw_vals[raw_vals > 0]
    clean_vals = clean_vals[clean_vals > 0]

    if len(raw_vals) > 0:
        sns.kdeplot(np.log10(raw_vals + 1e-6), ax=ax,
                    label='Before QC', color='gray', linestyle='--', linewidth=2)
    if len(clean_vals) > 0:
        sns.kdeplot(np.log10(clean_vals + 1e-6), ax=ax,
                    label='After QC', color='darkblue', linewidth=2.5)

    ax.set_xlabel(f'log$_{{10}}$({display})', fontsize=14)
    ax.set_ylabel('Density', fontsize=14)
    ax.tick_params(axis='both', labelsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if i == 0:
        ax.legend(frameon=False, fontsize=13, loc='upper left', labelspacing=0.25)

plt.tight_layout()
plt.savefig(os.path.join(SI_DIR, 'Fig_S4_WQ_Params.png'), dpi=600,
            bbox_inches='tight', facecolor='white')
plt.close()

print("All tasks completed.")