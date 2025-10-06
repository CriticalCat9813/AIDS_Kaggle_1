from pathlib import Path
import numpy as np, pandas as pd

RNG = 42
np.random.seed(RNG)

DO_TUNE = True
N_ITER_TUNE = 20


DATA_DIR = Path(r"C:\Users\aarav\Downloads\iisc-umc-301-kaggle-competition-1")  

train = pd.read_csv(DATA_DIR / "train.csv")
test  = pd.read_csv(DATA_DIR / "test.csv")
sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

extra_in_train = list(set(train.columns) - set(test.columns))
y_col = "song_popularity" if "song_popularity" in extra_in_train else extra_in_train[0]
id_col = sample_sub.columns[0]
print(f"Target: {y_col} | Submission ID column: {id_col}")

X = train.drop(columns=[y_col], errors="ignore").copy()
y = train[y_col].copy()

for c in [id_col, "id", "ID"]:
    if c in X.columns: X.drop(columns=[c], inplace=True, errors="ignore")
    if c in test.columns: test.drop(columns=[c], inplace=True, errors="ignore")

def add_feats(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "song_duration_ms" in df.columns:
        df["duration_min"] = df["song_duration_ms"] / 60000.0
        df["log_duration"] = np.log1p(df["song_duration_ms"])
    if "tempo" in df.columns:
        df["log_tempo"] = np.log1p(df["tempo"])
    if {"energy","danceability"}.issubset(df.columns):
        df["energy_x_danceability"] = df["energy"] * df["danceability"]
    if {"energy","audio_valence"}.issubset(df.columns):
        df["energy_x_valence"] = df["energy"] * df["audio_valence"]
    if {"acousticness","instrumentalness"}.issubset(df.columns):
        df["acoustic_x_instr"] = df["acousticness"] * df["instrumentalness"]
    if "loudness" in df.columns:
        df["loudness_pos"] = -df["loudness"]
        df["loudness_sq"]  = df["loudness"]**2
    return df

X = add_feats(X)
test_X = add_feats(test)

cat_like = [c for c in ["key", "time_signature", "mode", "audio_mode"] if c in X.columns]
num_cols = X.select_dtypes(include=["number"]).columns.tolist()
for c in cat_like:
    if c in num_cols: num_cols.remove(c)
cat_cols = cat_like + X.select_dtypes(include=["object","category","bool"]).columns.tolist()
cat_cols = sorted(list(dict.fromkeys(cat_cols)))

print("Numeric cols:", num_cols)
print("Categorical cols:", cat_cols)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

lin_pre = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ],
    remainder="drop"
)

tree_pre = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ],
    remainder="drop"
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

models = {
    "logreg_bal": Pipeline([
        ("pre", lin_pre),
        ("clf", LogisticRegression(max_iter=4000, class_weight="balanced",
                                   solver="lbfgs", random_state=RNG))
    ]),
    "rf_bal": Pipeline([
        ("pre", tree_pre),
        ("clf", RandomForestClassifier(
            n_estimators=700, max_depth=None, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1, random_state=RNG))
    ]),
    "gbc": Pipeline([
        ("pre", tree_pre),
        ("clf", GradientBoostingClassifier(
            n_estimators=900, learning_rate=0.045, max_depth=3, random_state=RNG))
    ]),
}

try:
    from xgboost import XGBClassifier
    neg, pos = (y==0).sum(), (y==1).sum()
    spw = max(1.0, neg / max(1, pos))
    models["xgb"] = Pipeline([
        ("pre", tree_pre),
        ("clf", XGBClassifier(
            n_estimators=950, max_depth=6, learning_rate=0.045,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            objective="binary:logistic", eval_metric="auc",
            tree_method="hist", random_state=RNG, n_jobs=-1,
            scale_pos_weight=spw))
    ])
except Exception as e:
    print("[info] XGBoost not available:", e)

try:
    from lightgbm import LGBMClassifier
    models["lgbm"] = Pipeline([
        ("pre", tree_pre),
        ("clf", LGBMClassifier(
            n_estimators=1600, learning_rate=0.03, num_leaves=64,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            random_state=RNG, n_jobs=-1, class_weight="balanced"))
    ])
except Exception as e:
    print("[info] LightGBM not available:", e)

try:
    from catboost import CatBoostClassifier
    models["cat"] = Pipeline([
        ("pre", tree_pre),
        ("clf", CatBoostClassifier(
            iterations=1500, learning_rate=0.03, depth=6,
            loss_function="Logloss", eval_metric="AUC",
            auto_class_weights="Balanced", random_seed=RNG,
            verbose=False))
    ])
except Exception as e:
    print("[info] CatBoost not available:", e)

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RNG)

oof_probs = {}
test_probs = {}
aucs = {}

if DO_TUNE:
    from sklearn.model_selection import RandomizedSearchCV
    from scipy.stats import randint, uniform

    if "rf_bal" in models:
        rf = models["rf_bal"]
        param_rf = {
            "clf__n_estimators": randint(400, 1200),
            "clf__max_depth": randint(4, 18),
            "clf__min_samples_leaf": randint(1, 6),
        }
        tuner = RandomizedSearchCV(rf, param_rf, n_iter=N_ITER_TUNE, scoring="roc_auc",
                                   cv=3, n_jobs=-1, random_state=RNG, verbose=1)
        tuner.fit(X, y)
        models["rf_bal"] = tuner.best_estimator_
        print("[tune] rf_bal best params:", tuner.best_params_, "AUC:", tuner.best_score_)

    if "gbc" in models:
        gbc = models["gbc"]
        param_gbc = {
            "clf__n_estimators": randint(600, 1500),
            "clf__learning_rate": uniform(0.01, 0.07),
            "clf__max_depth": randint(2, 5),
        }
        tuner = RandomizedSearchCV(gbc, param_gbc, n_iter=N_ITER_TUNE, scoring="roc_auc",
                                   cv=3, n_jobs=-1, random_state=RNG, verbose=1)
        tuner.fit(X, y)
        models["gbc"] = tuner.best_estimator_
        print("[tune] gbc best params:", tuner.best_params_, "AUC:", tuner.best_score_)

for name, pipe in models.items():
    oof = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, oof)
    aucs[name] = float(auc)
    oof_probs[name] = oof
    print(f"{name:10s} | AUC (OOF) = {auc:.5f}")
    pipe.fit(X, y)
    test_probs[name] = pipe.predict_proba(test_X)[:, 1]

names_all = list(test_probs.keys())
w = np.maximum(np.array([aucs[n] for n in names_all]) - 0.5, 1e-6)
w = w / w.sum()
ens_avg_prob = np.average(np.column_stack([oof_probs[n] for n in names_all]), axis=1, weights=w)
ens_avg_auc = roc_auc_score(y, ens_avg_prob)
print(f"\nAUC-weighted average OOF AUC = {ens_avg_auc:.5f} | weights = {dict(zip(names_all, np.round(w,3)))}")

from sklearn.linear_model import LogisticRegression
top_k = 4
sorted_models = sorted(aucs.items(), key=lambda kv: kv[1], reverse=True)
keep = [m for m,_ in sorted_models[:min(top_k, len(sorted_models))]]
print("Stacking on models:", keep)

X_meta = np.column_stack([oof_probs[m] for m in keep])
meta = LogisticRegression(max_iter=2000, solver="lbfgs", class_weight="balanced", random_state=RNG)
meta.fit(X_meta, y)
oof_meta = meta.predict_proba(X_meta)[:, 1]
stack_auc = roc_auc_score(y, oof_meta)
print(f"Stacked OOF AUC = {stack_auc:.5f}")

T_meta = np.column_stack([test_probs[m] for m in keep])
stack_prob = meta.predict_proba(T_meta)[:, 1]

use_stack = stack_auc >= ens_avg_auc
final_prob = stack_prob if use_stack else np.average(
    np.column_stack([test_probs[n] for n in names_all]), axis=1, weights=w)

print("Using:", "STACKING" if use_stack else "AUC-WEIGHTED AVERAGE")

sub = sample_sub.copy()
pred_col = sub.columns[1]
sub[pred_col] = np.clip(final_prob, 0.0, 1.0)
out_path = DATA_DIR / "submission.csv"
sub.to_csv(out_path, index=False)
print("Wrote probabilities to:", out_path)
