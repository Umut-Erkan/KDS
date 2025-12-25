import pandas as pd
import numpy as np
import time
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, accuracy_score, roc_auc_score,
    f1_score, precision_score, recall_score
)

# Boosting Algoritmaları
from sklearn.ensemble import HistGradientBoostingClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


# =========================
# 1) VERİYİ YÜKLE & HAZIRLA
# =========================
np.random.seed(42)

data = pd.read_csv("cardio_train.csv", delimiter=";")

# BMI ve yaş
data["bmi"] = data["weight"] / ((data["height"] / 100) ** 2)
data["age_years"] = (data["age"] / 365.25).round().astype(int)

# Temizleme (senin kuralların)
data = data[(data["height"] >= 130) & (data["height"] <= 200)]
data = data[(data["weight"] >= 40) & (data["weight"] <= 180)]
data = data[(data["bmi"] >= 15) & (data["bmi"] <= 50)]

# smoke tersleme (senin yaptığın gibi)
data["smoke"] = data["smoke"].apply(lambda x: 1 if x == 0 else (0 if x == 1 else x))

# Kan basıncı kategorileri (Normal=0, sonra 1..4)
conditions = [
    ((data["ap_hi"] >= 130) & (data["ap_hi"] <= 139) & (data["ap_lo"] >= 85) & (data["ap_lo"] <= 89)),
    ((data["ap_hi"] >= 140) & (data["ap_hi"] <= 159) & (data["ap_lo"] >= 90) & (data["ap_lo"] <= 99)),
    ((data["ap_hi"] >= 160) & (data["ap_hi"] <= 179) & (data["ap_lo"] >= 100) & (data["ap_lo"] <= 109)),
    ((data["ap_hi"] >= 180) & (data["ap_lo"] >= 110)),
]
values = [1, 2, 3, 4]
data["blood_pressure"] = np.select(conditions, values, default=0)

# Genetik yatkınlık
eklenecek_degerler = [0.2, 0.6, 0.8]
data["Genetik"] = np.random.choice(eklenecek_degerler, size=len(data), p=[0.33, 0.34, 0.33])

# Özellikler ve hedef
features = [
    "age_years", "gender", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "smoke", "alco", "active", "bmi",
    "blood_pressure", "Genetik"
]
X = data[features]
y = data["cardio"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Ölçeklendirme (ağaç modellerinde şart değil ama senin akışın böyleydi)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# =========================
# 2) MODELLER
# =========================
models = {
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_depth=None,
        max_leaf_nodes=34,
        learning_rate=0.1,
        max_iter=100,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42
    ),
    "XGBoost": XGBClassifier(
        max_depth=6,
        learning_rate=0.1,
        n_estimators=100,
        min_child_weight=20,
        reg_lambda=1.0,
        random_state=42,
        eval_metric="logloss"
    ),
    "LightGBM": LGBMClassifier(
        num_leaves=34,
        learning_rate=0.1,
        n_estimators=100,
        min_child_samples=20,
        reg_lambda=1.0,
        random_state=42,
        verbose=-1
    ),
    "CatBoost": CatBoostClassifier(
        depth=6,
        learning_rate=0.1,
        iterations=100,
        l2_leaf_reg=1.0,
        random_state=42,
        verbose=False
    ),
    "GradientBoosting": GradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.1,
        n_estimators=100,
        min_samples_leaf=20,
        random_state=42
    ),
}


# =========================
# 3) EĞİT - DEĞERLENDİR
# (Konsola hiç basmıyoruz)
# =========================
results = []

for model_name, model in models.items():
    start_time = time.time()

    if model_name == "CatBoost":
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]

    training_time = time.time() - start_time

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_test, y_pred)
    sensitivity = recall_score(y_test, y_pred)        # Recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = precision_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_proba)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "AUC": auc_score,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "Precision": precision,
        "F1": f1,
        "Training Time (s)": training_time
    })


# =========================
# 4) AHP (7 KRİTER)
# =========================
def ahp_weights_from_matrix(A: np.ndarray):
    """Özvektör yöntemi + Consistency Ratio (CR)."""
    eigvals, eigvecs = np.linalg.eig(A)
    idx = np.argmax(eigvals.real)
    w = eigvecs[:, idx].real
    w = np.abs(w)
    w = w / w.sum()

    n = A.shape[0]
    lambda_max = eigvals.real[idx]
    CI = (lambda_max - n) / (n - 1)

    RI_table = {1:0.00, 2:0.00, 3:0.58, 4:0.90, 5:1.12, 6:1.24, 7:1.32, 8:1.41, 9:1.45, 10:1.49}
    RI = RI_table.get(n, 1.49)
    CR = (CI / RI) if RI > 0 else 0.0
    return w, float(CR)

def minmax_norm(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    if hi > lo:
        return (s - lo) / (hi - lo)
    return pd.Series(np.zeros(len(s)), index=s.index)

results_df = pd.DataFrame(results)

# Speed = 1 / time (daha yüksek daha iyi)
eps = 1e-9
results_df["Speed"] = 1.0 / (results_df["Training Time (s)"] + eps)

criteria = ["Sensitivity", "AUC", "F1", "Specificity", "Precision", "Accuracy", "Speed"]

# Pairwise AHP matrisi (7x7) — istersen değerleri değiştirebilirsin
A = np.array([
    [1,   3,   4,   3,   5,   5,   7],
    [1/3, 1,   2,   2,   3,   3,   6],
    [1/4, 1/2, 1,   2,   2,   3,   5],
    [1/3, 1/2, 1/2, 1,   2,   3,   5],
    [1/5, 1/3, 1/2, 1/2, 1,   2,   4],
    [1/5, 1/3, 1/3, 1/3, 1/2, 1,   3],
    [1/7, 1/6, 1/5, 1/5, 1/4, 1/3, 1]
], dtype=float)

ahp_w, cr = ahp_weights_from_matrix(A)

# Normalize metrikler ve AHP skor
norm_df = results_df.copy()
for c in criteria:
    norm_df[c] = minmax_norm(results_df[c])

contrib = norm_df[criteria].mul(ahp_w, axis=1)

# AHP katkıları ve toplam skor
for i, c in enumerate(criteria):
    results_df[f"{c}_AHP"] = contrib.iloc[:, i]

results_df["AHP Score"] = contrib.sum(axis=1)

# =========================
# 5) SADECE AHP ÇIKTISI
# =========================
A_df = pd.DataFrame(A, index=criteria, columns=criteria)
w_df = pd.DataFrame({"Criterion": criteria, "Weight": ahp_w, "Weight_%": ahp_w*100}).sort_values("Weight", ascending=False)

rank_cols = ["Model", "AHP Score"] + [f"{c}_AHP" for c in criteria]
rank_df = results_df[rank_cols].sort_values("AHP Score", ascending=False)

print("\n" + "="*70)
print("🧠 AHP (Tüm Metrikler) — SADECE AHP ÇIKTISI")
print("="*70)

print("\n[AHP Pairwise Matrix (7x7)]")
print(A_df.round(3).to_string())

print(f"\nConsistency Ratio (CR): {cr:.4f}  (Genelde < 0.10 iyi kabul edilir)")

print("\n[AHP Criterion Weights]")
print(w_df.round({"Weight":4, "Weight_%":2}).to_string(index=False))

print("\n[AHP Ranking (Model Bazlı) — AHP Katkıları + Toplam Skor]")
print(rank_df.round(6).to_string(index=False))

best = rank_df.iloc[0]
print("\n🏆 AHP'ye göre en iyi model:", best["Model"], "| AHP Score:", f"{best['AHP Score']:.6f}")

# İstersen dosyaya da kaydet (konsola basmaz)
rank_df.to_csv("model_ahp_ranking.csv", index=False)
w_df.to_csv("ahp_weights.csv", index=False)
