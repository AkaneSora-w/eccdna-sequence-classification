import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from collections import Counter
import math
import warnings

warnings.filterwarnings("ignore")

# ------------------------
# 1. FEATURE FUNCTIONS
# ------------------------
def gc_content(seq):
    if not seq: return 0
    return (seq.count('G') + seq.count('C')) / len(seq)

def shannon_entropy(seq):
    if not seq or len(seq) < 2: return 0
    counts = Counter(seq)
    probs = [c/len(seq) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs)

def circular_propensity(seq):
    table = {'AA': 0.06, 'AC': 0.23, 'AG': 0.16, 'AT': 0.34,
             'CA': 0.07, 'CC': 0.07, 'CG': 0.48, 'CT': 0.16,
             'GA': 0.20, 'GC': 0.09, 'GG': 0.07, 'GT': 0.23,
             'TA': 0.50, 'TC': 0.20, 'TG': 0.07, 'TT': 0.06}
    if len(seq) < 2: return 0
    return np.mean([table.get(seq[i:i+2], 0) for i in range(len(seq)-1)])

def gc_skew(seq):
    g, c = seq.count('G'), seq.count('C')
    return (g - c) / (g + c) if (g + c) > 0 else 0

def homopolymers(seq, k=4):
    if not seq: return 0
    count = 0
    for base in ['A', 'C', 'G', 'T']:
        count += seq.count(base * k)
    return count / len(seq)

# ------------------------
# 2. CHUNK + FEATURE AGGREGATION
# ------------------------
def extract_features_from_chunks(seq, window_size, step=None):
    if step is None:
        step = window_size  # no overlap

    # crea chunk
    chunks = [
        seq[i:i+window_size]
        for i in range(0, len(seq) - window_size + 1, step)
    ]

    if not chunks:
        chunks = [seq]

    # calcolo feature per chunk
    gc_vals = [gc_content(c) for c in chunks]
    ent_vals = [shannon_entropy(c) for c in chunks]
    prop_vals = [circular_propensity(c) for c in chunks]
    skew_vals = [gc_skew(c) for c in chunks]
    homo_vals = [homopolymers(c) for c in chunks]

    # aggregazione (questa è la "tabella finale")
    features = {}

    for name, values in zip(
        ['gc', 'entropy', 'propensity', 'skew', 'homo'],
        [gc_vals, ent_vals, prop_vals, skew_vals, homo_vals]
    ):
        features[f'{name}_mean'] = np.mean(values)
        features[f'{name}_std'] = np.std(values)
        features[f'{name}_max'] = np.max(values)
        #features[f'{name}_min'] = np.min(values)

    return features

# ------------------------
# 3. PIPELINE COMPLETA
# ------------------------
def run_chunk_feature_study(file_path, window_size=1000, overlap=False):
    print(f"\n--- ANALISI CHUNK + AGGREGAZIONE ---")
    print(f"Window size: {window_size} | Overlap: {overlap}")

    step = window_size // 2 if overlap else window_size

    df = pd.read_parquet(file_path)

    # pulizia
    df = df[df['sequence'].str.len() > 10].copy()

    print("Estrazione feature...")

    # costruzione dataset finale
    X = pd.DataFrame(
        df['sequence'].apply(
            lambda s: extract_features_from_chunks(s, window_size, step)
        ).tolist()
    )

    y = df['label'].values

    print(f"Numero feature totali: {X.shape[1]}")

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # modello migliorato
    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )

    print("\n--- RISULTATI SINGOLE FEATURE ---")
    for col in X.columns:
        model.fit(X_train[[col]], y_train)
        auc = roc_auc_score(
            y_test,
            model.predict_proba(X_test[[col]])[:, 1]
        )
        print(f"{col:<20} | AUC: {auc:.4f}")

    print("\n--- MODELLO COMPLETO ---")
    model.fit(X_train, y_train)
    auc_total = roc_auc_score(
        y_test,
        model.predict_proba(X_test)[:, 1]
    )
    print(f"AUC totale: {auc_total:.4f}")

# ------------------------
# 4. MAIN
# ------------------------
if __name__ == "__main__":
    dataset_path = "dataset_atlas_long_hg19_clean.parquet"

    # con o senza overlap
    run_chunk_feature_study(dataset_path, window_size=1000, overlap=True)

