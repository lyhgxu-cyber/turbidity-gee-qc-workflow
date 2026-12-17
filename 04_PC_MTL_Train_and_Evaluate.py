"""
04_PC_MTL_Train_and_Evaluate.py

Tasks performed
---------------
1. Station-independent 5-fold cross-validation of PC-MTL
   -> produces the "Full PC-MTL" row of Table 1 and Table 2 (mean ± SD R² per target)
2. Full-model training on the fixed representative split
   -> produces best_model_full.pth and the target scalers, used by all downstream analyses
3. Evaluation of the full model on the 3,603-sample independent test set
   -> produces Table S3 (full-model test R² and RMSE)

Input
-----
../data/LS_final_v1.csv
    Quality-controlled match-up dataset produced by 03_Data_Cleaning_and_QC.py
    (29,531 samples; 26,924 with complete features and targets).

Output
------
../output/test_stations.npy
    Station-independent 10% hold-out.
../output/best_model_full.pth
../output/scaler_opt_full.pkl, scaler_drv_full.pkl, scaler_tgt_full.pkl
../output/best_model_fold{0..4}.pth
../output/scaler_*_fold{0..4}.pkl
../output/training_history_full.csv
../output/cv_results.csv
../output/full_model_test_metrics.csv

Model
-----
PC_MTL_Net_Advanced(optics_dim=8, driver_dim=10, hidden_dim=64)
    optics_encoder : Linear(8, 64) -> BatchNorm1d -> GELU -> Dropout(0.2)
    turbidity_head : Linear(64, 1)
    driver_encoder : Linear(10, 64) -> BatchNorm1d -> GELU -> Dropout(0.2)
    fusion_layer   : GatedFusion(opt_dim=65, drv_dim=64, out_dim=64)
    biochem_head   : Linear(64, 32) -> GELU -> Linear(32, 3)

    Inputs : x_optics (8), x_drivers (10)
    Outputs: pred_logT (1), pred_bio (3)  # logTN, logTP, logCODMn

    Loss   : L = 0.5 * MSE(pred_logT, y_logT) + 1.5 * MSE(pred_bio, y_bio)

Training
--------
Optimizer        : Adam, lr = 1e-3, weight_decay = 1e-5
Batch size       : 512
Max epochs       : 200
Early stopping   : patience = 30 on validation loss
LR scheduler     : ReduceLROnPlateau (factor = 0.5, patience = 10)   [CV only]
Gradient clipping: max_norm = 1.0
Random seed      : 42 (Python, NumPy, PyTorch, cuDNN deterministic)
"""

import os
import random
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, Dataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error


# ==========================================
# Reproducibility
# ==========================================
def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)

# ==========================================
# Paths
# ==========================================
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_IN      = os.path.join(BASE_DIR, '..', 'data', 'LS_final_v1.csv')
OUT_DIR      = os.path.join(BASE_DIR, '..', 'output')
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[Setup] device = {DEVICE}")

# ==========================================
# Hyper-parameters
# ==========================================
BATCH_SIZE = 512
EPOCHS     = 200
LR         = 1e-3
WD         = 1e-5
PATIENCE   = 30
HIDDEN_DIM = 64

# ==========================================
# Feature and target definitions
# ==========================================
OPTICS_RAW   = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2']
OPTICS_COLS  = OPTICS_RAW + ['NDTI', 'BSI']                       # 8 features
DRIVER_COLS  = ['Precip_1d_mm', 'Precip_3d_mm', 'Precip_7d_mm',
                'LULC_Forest_Pct', 'LULC_Crop_Pct', 'LULC_Urban_Pct',
                'Lat_Norm', 'Lon_Norm', 'Time_Sin', 'Time_Cos']   # 10 features
TARGET_COLS  = ['logTurbidity', 'logTN', 'logTP', 'logCODMn']     # 4 targets
TARGET_NAMES = ['Turbidity', 'TN', 'TP', 'CODMn']                 # display names


# ==========================================
# Model definition
# ==========================================
class GatedFusion(nn.Module):
    """
    Optics-guided gated fusion layer (Eqs. 3-4 of the manuscript).

        g       = sigmoid(W_gate * [h_opt; y_turb; h_drv] + b_gate)
        h_fused = g * W_opt [h_opt; y_turb] + (1 - g) * W_drv h_drv
    """
    def __init__(self, opt_dim, drv_dim, out_dim):
        super().__init__()
        self.fc_opt = nn.Linear(opt_dim, out_dim)
        self.fc_drv = nn.Linear(drv_dim, out_dim)
        self.gate   = nn.Sequential(nn.Linear(opt_dim + drv_dim, out_dim), nn.Sigmoid())

    def forward(self, opt_feat, drv_feat):
        h_opt = self.fc_opt(opt_feat)
        h_drv = self.fc_drv(drv_feat)
        g = self.gate(torch.cat([opt_feat, drv_feat], dim=1))
        return g * h_opt + (1 - g) * h_drv


class PC_MTL_Net_Advanced(nn.Module):
    def __init__(self, optics_dim=8, driver_dim=10, hidden_dim=64):
        super().__init__()
        self.optics_encoder = nn.Sequential(
            nn.Linear(optics_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.turbidity_head = nn.Linear(hidden_dim, 1)
        self.driver_encoder = nn.Sequential(
            nn.Linear(driver_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.fusion_layer = GatedFusion(hidden_dim + 1, hidden_dim, hidden_dim)
        self.biochem_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 3),
        )

    def forward(self, x_optics, x_drivers):
        opt_feat    = self.optics_encoder(x_optics)
        pred_logT   = self.turbidity_head(opt_feat)
        drv_feat    = self.driver_encoder(x_drivers)
        opt_phys    = torch.cat([opt_feat, pred_logT], dim=1)
        fused_feat  = self.fusion_layer(opt_phys, drv_feat)
        pred_biochem = self.biochem_head(fused_feat)
        return pred_logT, pred_biochem


# ==========================================
# Utilities
# ==========================================
def inverse_targets(scaled_pred, scaler_tgt):
    """Inverse Z-score -> log10 -> physical units (NTU or mg/L)."""
    log_vals = scaler_tgt.inverse_transform(scaled_pred)
    return {
        'Turbidity': np.clip(10 ** log_vals[:, 0] - 1,     0, None),
        'TN':        np.clip(10 ** log_vals[:, 1] - 0.001, 0, None),
        'TP':        np.clip(10 ** log_vals[:, 2] - 0.001, 0, None),
        'CODMn':     np.clip(10 ** log_vals[:, 3] - 0.001, 0, None),
    }


def compute_metrics(y_true_log, y_pred_log, scaler_tgt):
    """R² and RMSE for the four targets in the original physical domain."""
    metrics = {}
    true_raw = inverse_targets(y_true_log, scaler_tgt)
    pred_raw = inverse_targets(y_pred_log, scaler_tgt)
    for name in TARGET_NAMES:
        yt = true_raw[name]
        yp = pred_raw[name]
        r2   = r2_score(yt, yp)
        rmse = np.sqrt(mean_squared_error(yt, yp))
        metrics[f'R2_{name}']   = r2
        metrics[f'RMSE_{name}'] = rmse
    return metrics


def train_model(X_opt_tr, X_drv_tr, Y_tr,
                X_opt_va, X_drv_va, Y_va,
                save_path=None, use_scheduler=False):
    """Train PC-MTL until early stopping. Returns (model, best_val_loss, history)."""
    train_ds = TensorDataset(
        torch.tensor(X_opt_tr, dtype=torch.float32),
        torch.tensor(X_drv_tr, dtype=torch.float32),
        torch.tensor(Y_tr,     dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(X_opt_va, dtype=torch.float32),
        torch.tensor(X_drv_va, dtype=torch.float32),
        torch.tensor(Y_va,     dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    model = PC_MTL_Net_Advanced(HIDDEN_DIM=HIDDEN_DIM
                                if False else None).to(DEVICE) \
            if False else PC_MTL_Net_Advanced(
                optics_dim=len(OPTICS_COLS),
                driver_dim=len(DRIVER_COLS),
                hidden_dim=HIDDEN_DIM).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10) if use_scheduler else None

    best_val = float('inf')
    patience = 0
    history  = []

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for xo, xd, y in train_loader:
            xo, xd, y = xo.to(DEVICE), xd.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            pT, pB = model(xo, xd)
            loss = 0.5 * criterion(pT, y[:, 0:1]) + 1.5 * criterion(pB, y[:, 1:4])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * xo.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xo, xd, y in val_loader:
                xo, xd, y = xo.to(DEVICE), xd.to(DEVICE), y.to(DEVICE)
                pT, pB = model(xo, xd)
                loss = 0.5 * criterion(pT, y[:, 0:1]) + 1.5 * criterion(pB, y[:, 1:4])
                val_loss += loss.item() * xo.size(0)
        val_loss /= len(val_ds)

        if scheduler is not None:
            scheduler.step(val_loss)

        history.append({'epoch': epoch + 1,
                        'train_loss': train_loss,
                        'val_loss': val_loss})

        if val_loss < best_val:
            best_val = val_loss
            patience = 0
            if save_path is not None:
                torch.save(model.state_dict(), save_path)
        else:
            patience += 1
            if patience >= PATIENCE:
                print(f"  early stop @ epoch {epoch + 1} (best_val={best_val:.4f})")
                break

    if save_path is not None:
        model.load_state_dict(torch.load(save_path, map_location=DEVICE))
    model.eval()
    return model, best_val, pd.DataFrame(history)


# ==========================================
# Data loading
# ==========================================
print(f"[Load] {DATA_IN}")
df = pd.read_csv(DATA_IN, low_memory=False)
df = df[df['Basin_ID'] != -1].copy()
df = df.dropna(subset=OPTICS_COLS + DRIVER_COLS + TARGET_COLS + ['Station_ID_En'])
print(f"[Load] {len(df)} samples, {df['Station_ID_En'].nunique()} stations")

# ==========================================
# Station-independent test / train+val split
# ==========================================
unique_stations = df['Station_ID_En'].unique()
np.random.seed(42)
test_stations = np.random.choice(
    unique_stations, size=int(0.1 * len(unique_stations)), replace=False)
np.save(os.path.join(OUT_DIR, 'test_stations.npy'), test_stations)

test_mask    = df['Station_ID_En'].isin(test_stations)
test_df      = df[test_mask].copy().reset_index(drop=True)
train_val_df = df[~test_mask].copy().reset_index(drop=True)

print(f"[Split] test        : {len(test_df)} samples, {test_df['Station_ID_En'].nunique()} stations")
print(f"[Split] train+val   : {len(train_val_df)} samples")


# ==========================================
# 1) Five-fold CV of PC-MTL
# ==========================================
print("\n" + "=" * 70)
print("[CV] Five-fold cross-validation of PC-MTL")
print("=" * 70)

groups = train_val_df['Station_ID_En'].values
gkf = GroupKFold(n_splits=5)
cv_rows = []

for fold, (tr_idx, te_idx) in enumerate(gkf.split(train_val_df, groups=groups)):
    print(f"\n--- Fold {fold + 1}/5 ---")
    set_seed(42 + fold)

    trval = train_val_df.iloc[tr_idx].copy()
    te    = train_val_df.iloc[te_idx].copy()

    # 20% of training stations held out for early stopping
    stations = trval['Station_ID_En'].unique()
    np.random.seed(42)
    val_stations = np.random.choice(
        stations, size=int(0.2 * len(stations)), replace=False)
    val_mask = trval['Station_ID_En'].isin(val_stations)
    tr = trval[~val_mask].copy()
    va = trval[val_mask].copy()
    print(f"  train {len(tr)}, val {len(va)}, test {len(te)}")

    # Fit scalers on this fold's training subset only
    so = StandardScaler().fit(tr[OPTICS_COLS])
    sd = StandardScaler().fit(tr[DRIVER_COLS])
    st = StandardScaler().fit(tr[TARGET_COLS])
    joblib.dump(so, os.path.join(OUT_DIR, f'scaler_opt_fold{fold}.pkl'))
    joblib.dump(sd, os.path.join(OUT_DIR, f'scaler_drv_fold{fold}.pkl'))
    joblib.dump(st, os.path.join(OUT_DIR, f'scaler_tgt_fold{fold}.pkl'))

    X_tr_o = so.transform(tr[OPTICS_COLS]);  X_tr_d = sd.transform(tr[DRIVER_COLS])
    X_va_o = so.transform(va[OPTICS_COLS]);  X_va_d = sd.transform(va[DRIVER_COLS])
    X_te_o = so.transform(te[OPTICS_COLS]);  X_te_d = sd.transform(te[DRIVER_COLS])
    Y_tr   = st.transform(tr[TARGET_COLS])
    Y_va   = st.transform(va[TARGET_COLS])
    Y_te   = st.transform(te[TARGET_COLS])

    save_path = os.path.join(OUT_DIR, f'best_model_fold{fold}.pth')
    model, _, _ = train_model(
        X_tr_o, X_tr_d, Y_tr, X_va_o, X_va_d, Y_va,
        save_path=save_path, use_scheduler=True)

    # Predict on fold's held-out stations
    model.eval()
    with torch.no_grad():
        pT, pB = model(
            torch.tensor(X_te_o, dtype=torch.float32).to(DEVICE),
            torch.tensor(X_te_d, dtype=torch.float32).to(DEVICE))
    pred_log = np.hstack([pT.cpu().numpy(), pB.cpu().numpy()])
    fold_metrics = compute_metrics(Y_te, pred_log, st)

    row = {'fold': fold}
    row.update(fold_metrics)
    cv_rows.append(row)

    print("  fold R²: " + ", ".join(
        f"{n}={fold_metrics[f'R2_{n}']:.3f}" for n in TARGET_NAMES))

cv_df = pd.DataFrame(cv_rows)
cv_df.to_csv(os.path.join(OUT_DIR, 'cv_results.csv'), index=False)

print("\n[CV] mean ± SD across 5 folds:")
for name in TARGET_NAMES:
    r2s = cv_df[f'R2_{name}'].values
    print(f"  {name:>10s}: R² = {r2s.mean():.3f} ± {r2s.std():.3f}   "
          f"RMSE = {cv_df[f'RMSE_{name}'].mean():.3f}")


# ==========================================
# 2) Full-model training (fixed split, Section 2.1)
# ==========================================
print("\n" + "=" * 70)
print("[Full] Full-model training on the fixed representative split")
print("=" * 70)
set_seed(42)

# Split 10% of train_val stations for validation
stations_tv = train_val_df['Station_ID_En'].unique()
np.random.seed(42)
val_stations = np.random.choice(
    stations_tv, size=int(0.1 * len(stations_tv)), replace=False)
val_mask = train_val_df['Station_ID_En'].isin(val_stations)
train_df = train_val_df[~val_mask].copy().reset_index(drop=True)
val_df   = train_val_df[val_mask].copy().reset_index(drop=True)
print(f"[Split] train {len(train_df)}, val {len(val_df)}, test {len(test_df)}")

scaler_opt = StandardScaler().fit(train_df[OPTICS_COLS])
scaler_drv = StandardScaler().fit(train_df[DRIVER_COLS])
scaler_tgt = StandardScaler().fit(train_df[TARGET_COLS])
joblib.dump(scaler_opt, os.path.join(OUT_DIR, 'scaler_opt_full.pkl'))
joblib.dump(scaler_drv, os.path.join(OUT_DIR, 'scaler_drv_full.pkl'))
joblib.dump(scaler_tgt, os.path.join(OUT_DIR, 'scaler_tgt_full.pkl'))

X_tr_o = scaler_opt.transform(train_df[OPTICS_COLS])
X_tr_d = scaler_drv.transform(train_df[DRIVER_COLS])
X_va_o = scaler_opt.transform(val_df[OPTICS_COLS])
X_va_d = scaler_drv.transform(val_df[DRIVER_COLS])
Y_tr   = scaler_tgt.transform(train_df[TARGET_COLS])
Y_va   = scaler_tgt.transform(val_df[TARGET_COLS])

full_ckpt = os.path.join(OUT_DIR, 'best_model_full.pth')
model_full, best_val, history = train_model(
    X_tr_o, X_tr_d, Y_tr, X_va_o, X_va_d, Y_va,
    save_path=full_ckpt, use_scheduler=False)
history.to_csv(os.path.join(OUT_DIR, 'training_history_full.csv'), index=False)
print(f"[Full] training done, best val loss = {best_val:.4f}")


# ==========================================
# 3) Evaluation on the independent test set
# ==========================================
print("\n" + "=" * 70)
print("[Eval] Full model on the 3,603-sample independent test set")
print("=" * 70)

X_te_o = scaler_opt.transform(test_df[OPTICS_COLS])
X_te_d = scaler_drv.transform(test_df[DRIVER_COLS])
Y_te   = scaler_tgt.transform(test_df[TARGET_COLS])

model_full.eval()
with torch.no_grad():
    pT, pB = model_full(
        torch.tensor(X_te_o, dtype=torch.float32).to(DEVICE),
        torch.tensor(X_te_d, dtype=torch.float32).to(DEVICE))
pred_log = np.hstack([pT.cpu().numpy(), pB.cpu().numpy()])

test_metrics = compute_metrics(Y_te, pred_log, scaler_tgt)
for name in TARGET_NAMES:
    print(f"  {name:>10s}: R² = {test_metrics[f'R2_{name}']:+.4f}   "
          f"RMSE = {test_metrics[f'RMSE_{name}']:.4f}")

pd.DataFrame([test_metrics]).to_csv(
    os.path.join(OUT_DIR, 'full_model_test_metrics.csv'), index=False)

print(f"\n[Done] All outputs written to {OUT_DIR}")