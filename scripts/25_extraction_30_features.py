import pandas as pd
import numpy as np
import math
from collections import Counter

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


# =========================================================
# CONFIG
# =========================================================

TAUS = [1, 2, 3, 4, 5]

RUN_SHORT = True
RUN_LONG = True

# Se vuoi fare una prova più rapida, metti un numero tipo 50000.
# Se lasci None usa tutto il dataset.
SAMPLE_ROWS = None


# =========================================================
# 1. FEATURE FUNCTIONS ORIGINALI
# =========================================================

def shannon_entropy(seq):
    if not seq or len(seq) < 2:
        return 0.0
    counts = Counter(seq)
    probs = [c / len(seq) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs)


def gc_content(seq):
    if not seq:
        return 0.0
    return (seq.count('G') + seq.count('C')) / len(seq)


def gc_skew(seq):
    g = seq.count('G')
    c = seq.count('C')
    return (g - c) / (g + c) if (g + c) > 0 else 0.0


def homopolymers(seq, k=4):
    if not seq:
        return 0.0
    count = 0
    for base in ['A', 'C', 'G', 'T']:
        count += seq.count(base * k)
    return count / len(seq)


def circular_propensity(seq):
    table = {
        'AA': 0.06, 'AC': 0.23, 'AG': 0.16, 'AT': 0.34,
        'CA': 0.07, 'CC': 0.07, 'CG': 0.48, 'CT': 0.16,
        'GA': 0.20, 'GC': 0.09, 'GG': 0.07, 'GT': 0.23,
        'TA': 0.50, 'TC': 0.20, 'TG': 0.07, 'TT': 0.06
    }
    if len(seq) < 2:
        return 0.0
    return np.mean([table.get(seq[i:i+2], 0.0) for i in range(len(seq) - 1)])


# =========================================================
# 2. MUTUAL INFORMATION / RESOLVED MUTUAL INFORMATION
# =========================================================

def safe_log2(x):
    return math.log2(x) if x > 0 else 0.0


def _pairs_xy(seq, tau, drop_N=True):
    if not isinstance(seq, str):
        return []

    seq = seq.upper()
    pairs = []

    for i in range(len(seq) - tau):
        x = seq[i]
        y = seq[i + tau]

        if drop_N and (x not in "ACGT" or y not in "ACGT"):
            continue

        pairs.append((x, y))

    return pairs


def mutual_information(seq: str, tau: int, drop_N=True, alpha=0.5, mm_correction=True) -> float:
    """
    MI con add-alpha smoothing + (opzionale) correzione Miller-Madow.
    """
    pairs = _pairs_xy(seq, tau, drop_N=drop_N)
    n = len(pairs)

    if n == 0:
        return 0.0

    bases = "ACGT"

    pair_counts = Counter(pairs)
    x_counts = Counter([p[0] for p in pairs])
    y_counts = Counter([p[1] for p in pairs])

    n_xy = n + alpha * (4 * 4)
    n_x = n + alpha * 4
    n_y = n + alpha * 4

    mi = 0.0
    for x in bases:
        for y in bases:
            c_xy = pair_counts.get((x, y), 0)
            p_xy = (c_xy + alpha) / n_xy
            p_x = (x_counts.get(x, 0) + alpha) / n_x
            p_y = (y_counts.get(y, 0) + alpha) / n_y
            mi += p_xy * safe_log2(p_xy / (p_x * p_y))

    if mm_correction:
        bias = ((4 - 1) * (4 - 1)) / (2 * n * math.log(2))
        mi = mi - bias

    return max(0.0, mi)


def resolved_mutual_information(seq: str, tau: int, drop_N=True, alpha=0.5):
    """
    rMI per base iniziale: restituisce 4 valori (A, C, G, T).
    """
    pairs = _pairs_xy(seq, tau, drop_N=drop_N)
    n = len(pairs)

    out = {b: 0.0 for b in "ACGT"}
    if n == 0:
        return out

    bases = "ACGT"
    pair_counts = Counter(pairs)
    x_counts = Counter([p[0] for p in pairs])
    y_counts = Counter([p[1] for p in pairs])

    n_xy = n + alpha * (4 * 4)
    n_x = n + alpha * 4
    n_y = n + alpha * 4

    for x in bases:
        for y in bases:
            c_xy = pair_counts.get((x, y), 0)
            p_xy = (c_xy + alpha) / n_xy
            p_x = (x_counts.get(x, 0) + alpha) / n_x
            p_y = (y_counts.get(y, 0) + alpha) / n_y
            out[x] += p_xy * safe_log2(p_xy / (p_x * p_y))

    return out


# =========================================================
# 3. FEATURE LIST
# =========================================================

BASE_FEATURES = [
    "entropy",
    "gc_content",
    "gc_skew",
    "homopolymers",
    "circular_propensity"
]

MI_FEATURES = [f"mi_tau{tau}" for tau in TAUS]

RMI_FEATURES = []
for tau in TAUS:
    for base in "ACGT":
        RMI_FEATURES.append(f"rmi_{base}_tau{tau}")

ALL_FEATURES = BASE_FEATURES + MI_FEATURES + RMI_FEATURES


# =========================================================
# 4. FEATURE EXTRACTION
# =========================================================

def add_all_features(df):
    df = df.copy()
    df = df[df["sequence"].notna()].copy()
    df = df[df["sequence"].str.len() > 10].copy()

    print("Estrazione 5 feature originali...")
    df["entropy"] = df["sequence"].apply(shannon_entropy)
    df["gc_content"] = df["sequence"].apply(gc_content)
    df["gc_skew"] = df["sequence"].apply(gc_skew)
    df["homopolymers"] = df["sequence"].apply(lambda s: homopolymers(s, k=4))
    df["circular_propensity"] = df["sequence"].apply(circular_propensity)

    print("Estrazione 25 feature MI/rMI...")
    for tau in TAUS:
        print(f"  -> tau = {tau}")
        df[f"mi_tau{tau}"] = df["sequence"].apply(lambda s: mutual_information(s, tau=tau))

        rmi_dicts = df["sequence"].apply(lambda s: resolved_mutual_information(s, tau=tau))
        for base in "ACGT":
            df[f"rmi_{base}_tau{tau}"] = rmi_dicts.apply(lambda d: d[base])

    return df


# =========================================================
# 5. BENCHMARK MODELLI
# =========================================================

def compare_models(X_train, X_test, y_train, y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            eval_metric='logloss',
            random_state=42
        ),
        "MLP": MLPClassifier(hidden_layer_sizes=(50, 20), max_iter=500, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    }

    results = []

    for name, model in models.items():
        print(f"Addestramento {name}...")

        use_scaled = name in ["Logistic Regression", "MLP", "KNN"]
        X_tr = X_train_scaled if use_scaled else X_train
        X_te = X_test_scaled if use_scaled else X_test

        model.fit(X_tr, y_train)

        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]

        results.append({
            "Modello": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4)
        })

    df_res = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
    print("\n--- RISULTATI COMPARATIVI ---")
    print(df_res.to_string(index=False))
    return df_res


# =========================================================
# 6. RUN SU UN DATASET
# =========================================================

def run_dataset(input_file, dataset_name, output_file):
    print(f"\n{'=' * 50}")
    print(f"DATASET: {dataset_name}")
    print(f"{'=' * 50}")

    df = pd.read_parquet(input_file)

    if SAMPLE_ROWS is not None:
        df = df.sample(SAMPLE_ROWS, random_state=42)
        print(f"Uso un campione di {len(df)} righe")

    df = add_all_features(df)

    print("\nStatistiche medie per label (prime feature principali):")
    print(df.groupby("label")[BASE_FEATURES + MI_FEATURES].mean())

    df.to_parquet(output_file, index=False)
    print(f"\nDataset salvato in: {output_file}")

    X = df[ALL_FEATURES].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    results = compare_models(X_train, X_test, y_train, y_test)
    return df, results


# =========================================================
# 7. MAIN
# =========================================================

if __name__ == "__main__":
    if RUN_SHORT:
        short_df, short_results = run_dataset(
            input_file="dataset_atlas_short_hg19_clean.parquet",
            dataset_name="SHORT",
            output_file="dataset_short_with_30_features.parquet"
        )

    if RUN_LONG:
        long_df, long_results = run_dataset(
            input_file="dataset_atlas_long_hg19_clean.parquet",
            dataset_name="LONG",
            output_file="dataset_long_with_30_features.parquet"
        )


