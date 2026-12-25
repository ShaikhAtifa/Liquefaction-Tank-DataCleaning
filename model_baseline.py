"""
Baseline models and an honest evaluation for the cleaned tank column data.

Run after clean_tanks.py has produced outputs/model_ready.csv:

    python3 clean_tanks.py path/to/workbook.xlsx
    python3 model_baseline.py

What it does
1. Keeps classes with at least MIN_ROWS real rows (smaller classes cannot be evaluated reliably).
2. Compares several models with repeated stratified cross-validation on real rows only.
3. Shows the effect of evaluation order: augmenting and oversampling BEFORE splitting
   (leaky) versus splitting real rows FIRST and augmenting only the training data (honest).

Writes outputs/model_results.md.
"""
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
MIN_ROWS = 5
FEATURES = ["pcd", "weight", "elevation", "legs"]
SEED = 42

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False


def load_model_data() -> pd.DataFrame:
    path = OUT / "model_ready.csv"
    if not path.exists():
        raise SystemExit("outputs/model_ready.csv not found. Run clean_tanks.py first.")
    df = pd.read_csv(path)
    counts = df["letter"].value_counts()
    kept = df[df["letter"].map(counts) >= MIN_ROWS].copy()
    if kept["letter"].nunique() < 2:
        raise SystemExit("Fewer than two classes have enough rows to evaluate.")
    return kept


def candidate_models():
    models = {
        "Always predict largest class": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "K-nearest neighbours (k=3)": make_pipeline(StandardScaler(), KNeighborsClassifier(3)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10)),
        "Random forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "Extra trees": ExtraTreesClassifier(n_estimators=300, random_state=SEED),
    }
    if HAS_XGB:
        models["XGBoost (shallow)"] = XGBClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.1, subsample=0.8, random_state=SEED)
    return models


def compare_models(X, y):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    rows = []
    for name, model in candidate_models().items():
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        rows.append((name, scores.mean(), scores.std()))
    return rows


def augment(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Copy each class with fewer than 5 rows up to 5, with +/-5% noise on the numeric features."""
    out = [df]
    for _, group in df.groupby("letter"):
        for _ in range(max(0, 5 - len(group))):
            s = group.sample(1, random_state=int(rng.integers(1_000_000_000))).copy()
            for c in FEATURES:
                s[c] = s[c] * (1 + rng.uniform(-0.05, 0.05))
            out.append(s)
    return pd.concat(out, ignore_index=True)


def oversample(X, y):
    k = max(1, min(5, min(Counter(y).values()) - 1))
    return SMOTE(k_neighbors=k, random_state=SEED).fit_resample(X, y)


def leaky_vs_honest(df: pd.DataFrame):
    if not HAS_SMOTE:
        return None
    rng = np.random.default_rng(SEED)
    rf = RandomForestClassifier(n_estimators=300, random_state=SEED)

    # Leaky: augment and oversample everything, then split
    leaky = []
    for seed in range(10):
        d = augment(df, rng)
        Xr, yr = oversample(d[FEATURES].values, d["letter"].values)
        Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.2, random_state=seed, stratify=yr)
        leaky.append(rf.fit(Xtr, ytr).score(Xte, yte))

    # Honest: split real rows first, augment and oversample only the training fold
    honest = []
    X_all, y_all = df[FEATURES].values, df["letter"].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in skf.split(X_all, y_all):
        d = augment(df.iloc[tr], rng)
        Xr, yr = oversample(d[FEATURES].values, d["letter"].values)
        honest.append(rf.fit(Xr, yr).score(X_all[te], y_all[te]))

    return (np.mean(leaky), np.std(leaky)), (np.mean(honest), np.std(honest))


def write_results(df, rows, lvh):
    lines = ["# Model results\n"]
    lines.append(f"Rows used: {len(df)} across {df['letter'].nunique()} classes "
                 f"(classes with at least {MIN_ROWS} rows). Features: {', '.join(FEATURES)}.\n")
    lines.append("Class sizes: " + ", ".join(f"{k}: {v}" for k, v in df['letter'].value_counts().sort_index().items()) + "\n")
    lines.append("## Model comparison (5-fold stratified CV, repeated 10 times, real rows only)\n")
    lines.append("| Model | Accuracy (mean) | Std |")
    lines.append("|---|---|---|")
    for name, mean, std in sorted(rows, key=lambda r: -r[1]):
        lines.append(f"| {name} | {mean:.3f} | {std:.3f} |")
    lines.append("")
    if not HAS_XGB:
        lines.append("XGBoost was not run because the xgboost package is not installed.\n")
    lines.append("## Effect of evaluation order (random forest)\n")
    if lvh is None:
        lines.append("Skipped: imbalanced-learn is not installed.\n")
    else:
        (lm, ls), (hm, hs) = lvh
        lines.append("| Method | Accuracy (mean) | Std |")
        lines.append("|---|---|---|")
        lines.append(f"| Augment and oversample before split (leaky) | {lm:.3f} | {ls:.3f} |")
        lines.append(f"| Split first, augment training data only (honest) | {hm:.3f} | {hs:.3f} |")
        lines.append("")
        lines.append("The leaky figure is higher because synthetic copies of training rows appear in the test set. "
                     "Report the honest figure.\n")
    lines.append("## Limitations\n")
    lines.append("- Very small dataset. Differences between models are within the spread of the scores.")
    lines.append("- Classes with few rows are unreliable. Report them as limited, not balanced with synthetic copies.")
    lines.append("- Tank family and class are confounded in this data, so a model may learn the family rather than the design rule.")
    (OUT / "model_results.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    df = load_model_data()
    X = df[FEATURES].values
    y = LabelEncoder().fit_transform(df["letter"])
    rows = compare_models(X, y)
    lvh = leaky_vs_honest(df)
    write_results(df, rows, lvh)
    summary = {
        "rows": len(df),
        "classes": int(df["letter"].nunique()),
        "models": {name: round(mean, 3) for name, mean, _ in rows},
        "leaky_vs_honest": None if lvh is None else {
            "leaky": round(lvh[0][0], 3), "honest": round(lvh[1][0], 3)},
    }
    print(json.dumps(summary, indent=2))
    print(f"\nWritten to {OUT / 'model_results.md'}")


if __name__ == "__main__":
    main()
