"""
30_extract_30_features_soft_circ.py

Estrae 30 feature su sequenze intere:
- 5 feature biofisiche originali, usando circular_propensity_soft
- 5 feature Mutual Information (MI), tau = 1..5
- 20 feature Resolved Mutual Information (rMI), 4 basi x tau = 1..5

Questo script NON addestra modelli: salva solo i parquet con le feature.
Il benchmark è nello script 31_benchmark_30_features_soft_circ_with_pytorch.py.
"""

import math
from collections import Counter
from pathlib import Path

import pandas as pd


# =========================================================
# CONFIG
# =========================================================

RUN_SHORT = True
RUN_LONG = True

SHORT_INPUT = "dataset_atlas_short_hg19_clean.parquet"
LONG_INPUT = "dataset_atlas_long_hg19_clean.parquet"

# Range usato dalla circular propensity soft.
# Per il risultato principale sul Long globale usare 4-12.
# Per test alternativi puoi cambiare questi valori, ad esempio 8-30 o 20-50.
CIRC_MIN_K = 4
CIRC_MAX_K = 12

TAUS = [1, 2, 3, 4, 5]

# Se vuoi fare una prova veloce, metti ad esempio 50000.
# Se None, usa tutto il dataset.
SAMPLE_ROWS = None

# I file di output includono il range k per evitare overwrite tra esperimenti.
SHORT_OUTPUT = f"dataset_short_30_features_soft_circ_k{CIRC_MIN_K}_{CIRC_MAX_K}.parquet"
LONG_OUTPUT = f"dataset_long_30_features_soft_circ_k{CIRC_MIN_K}_{CIRC_MAX_K}.parquet"


# =========================================================
# FEATURE FUNCTIONS
# =========================================================

def clean_sequence(seq: str) -> str:
    if not isinstance(seq, str):
        return ""
    return seq.upper()


def shannon_entropy(seq: str) -> float:
    seq = clean_sequence(seq)
    if len(seq) < 2:
        return 0.0

    counts = Counter(seq)
    probs = [c / len(seq) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs if p > 0)


def gc_content(seq: str) -> float:
    seq = clean_sequence(seq)
    if not seq:
        return 0.0

    return (seq.count("G") + seq.count("C")) / len(seq)


def gc_skew(seq: str) -> float:
    seq = clean_sequence(seq)
    g = seq.count("G")
    c = seq.count("C")

    return (g - c) / (g + c) if (g + c) > 0 else 0.0


def homopolymers(seq: str, k: int = 4) -> float:
    seq = clean_sequence(seq)
    if not seq:
        return 0.0

    count = sum(seq.count(base * k) for base in ["A", "C", "G", "T"])
    return count / len(seq)


def circular_propensity_soft(seq: str, min_k: int = CIRC_MIN_K, max_k: int = CIRC_MAX_K) -> float:
    """
    Circular propensity soft:
    misura la similarità tra testa e coda della sequenza.

    Per ogni k in [min_k, max_k]:
    - confronta il prefisso di lunghezza k con il suffisso di lunghezza k;
    - calcola la frazione di basi uguali;
    - restituisce il massimo score osservato.

    Output in [0, 1].
    """
    seq = clean_sequence(seq)
    if not seq:
        return 0.0

    length = len(seq)
    if length < 2 * min_k:
        return 0.0

    upper_k = min(max_k, length // 2)
    best_score = 0.0

    for k in range(min_k, upper_k + 1):
        head = seq[:k]
        tail = seq[-k:]

        matches = sum(1 for a, b in zip(head, tail) if a == b)
        score = matches / k

        if score > best_score:
            best_score = score

    return best_score


# =========================================================
# MUTUAL INFORMATION / RESOLVED MUTUAL INFORMATION
# =========================================================

def safe_log2(x: float) -> float:
    return math.log2(x) if x > 0 else 0.0


def pairs_xy(seq: str, tau: int, drop_non_acgt: bool = True):
    seq = clean_sequence(seq)
    pairs = []

    for i in range(len(seq) - tau):
        x = seq[i]
        y = seq[i + tau]

        if drop_non_acgt and (x not in "ACGT" or y not in "ACGT"):
            continue

        pairs.append((x, y))

    return pairs


def mutual_information(seq: str, tau: int, alpha: float = 0.5, mm_correction: bool = True) -> float:
    """
    Mutual Information tra nucleotide in posizione i e nucleotide in posizione i+tau.
    Usa add-alpha smoothing e, opzionalmente, correzione Miller-Madow.
    """
    pairs = pairs_xy(seq, tau)
    n = len(pairs)

    if n == 0:
        return 0.0

    bases = "ACGT"

    pair_counts = Counter(pairs)
    x_counts = Counter(x for x, _ in pairs)
    y_counts = Counter(y for _, y in pairs)

    n_xy = n + alpha * 16
    n_x = n + alpha * 4
    n_y = n + alpha * 4

    mi = 0.0

    for x in bases:
        for y in bases:
            p_xy = (pair_counts.get((x, y), 0) + alpha) / n_xy
            p_x = (x_counts.get(x, 0) + alpha) / n_x
            p_y = (y_counts.get(y, 0) + alpha) / n_y

            mi += p_xy * safe_log2(p_xy / (p_x * p_y))

    if mm_correction:
        bias = ((4 - 1) * (4 - 1)) / (2 * n * math.log(2))
        mi -= bias

    return max(0.0, mi)


def resolved_mutual_information(seq: str, tau: int, alpha: float = 0.5) -> dict:
    """
    Resolved Mutual Information:
    scompone il contributo MI rispetto alla base iniziale A/C/G/T.
    Restituisce un dizionario con chiavi A, C, G, T.
    """
    pairs = pairs_xy(seq, tau)
    n = len(pairs)

    out = {base: 0.0 for base in "ACGT"}
    if n == 0:
        return out

    bases = "ACGT"

    pair_counts = Counter(pairs)
    x_counts = Counter(x for x, _ in pairs)
    y_counts = Counter(y for _, y in pairs)

    n_xy = n + alpha * 16
    n_x = n + alpha * 4
    n_y = n + alpha * 4

    for x in bases:
        for y in bases:
            p_xy = (pair_counts.get((x, y), 0) + alpha) / n_xy
            p_x = (x_counts.get(x, 0) + alpha) / n_x
            p_y = (y_counts.get(y, 0) + alpha) / n_y

            out[x] += p_xy * safe_log2(p_xy / (p_x * p_y))

    return out


# =========================================================
# FEATURE LIST
# =========================================================

BASE_FEATURES = [
    "entropy",
    "gc_content",
    "gc_skew",
    "homopolymers",
    "circular_propensity",
]

MI_FEATURES = [f"mi_tau{tau}" for tau in TAUS]

RMI_FEATURES = [
    f"rmi_{base}_tau{tau}"
    for tau in TAUS
    for base in "ACGT"
]

ALL_FEATURES = BASE_FEATURES + MI_FEATURES + RMI_FEATURES


# =========================================================
# FEATURE EXTRACTION
# =========================================================

def add_all_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df[df["sequence"].notna()].copy()
    df["sequence"] = df["sequence"].apply(clean_sequence)
    df = df[df["sequence"].str.len() > 10].copy()

    print("Estrazione 5 feature biofisiche...")
    df["entropy"] = df["sequence"].apply(shannon_entropy)
    df["gc_content"] = df["sequence"].apply(gc_content)
    df["gc_skew"] = df["sequence"].apply(gc_skew)
    df["homopolymers"] = df["sequence"].apply(lambda seq: homopolymers(seq, k=4))
    df["circular_propensity"] = df["sequence"].apply(circular_propensity_soft)

    print("Estrazione 25 feature MI/rMI...")
    for tau in TAUS:
        print(f"  -> tau = {tau}")

        df[f"mi_tau{tau}"] = df["sequence"].apply(lambda seq: mutual_information(seq, tau=tau))

        rmi_values = df["sequence"].apply(lambda seq: resolved_mutual_information(seq, tau=tau))
        for base in "ACGT":
            df[f"rmi_{base}_tau{tau}"] = rmi_values.apply(lambda d: d[base])

    return df


def run_extraction(input_file: str, dataset_name: str, output_file: str) -> pd.DataFrame:
    print("\n" + "=" * 80)
    print(f"DATASET: {dataset_name}")
    print("=" * 80)

    if not Path(input_file).exists():
        raise FileNotFoundError(f"File non trovato: {input_file}")

    df = pd.read_parquet(input_file)

    if SAMPLE_ROWS is not None:
        df = df.sample(min(SAMPLE_ROWS, len(df)), random_state=42)
        print(f"Uso un campione di {len(df)} righe")

    df = add_all_features(df)

    print("\nStatistiche medie per label:")
    print(df.groupby("label")[BASE_FEATURES + MI_FEATURES].mean())

    df.to_parquet(output_file, index=False)
    print(f"\nDataset salvato in: {output_file}")
    print(f"Numero feature estratte: {len(ALL_FEATURES)}")

    return df


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    print("=== ESTRAZIONE 30 FEATURE CON CIRCULAR PROPENSITY SOFT ===")
    print(f"Circular propensity soft k-range: {CIRC_MIN_K}-{CIRC_MAX_K}")

    if RUN_SHORT:
        run_extraction(
            input_file=SHORT_INPUT,
            dataset_name="SHORT",
            output_file=SHORT_OUTPUT,
        )

    if RUN_LONG:
        run_extraction(
            input_file=LONG_INPUT,
            dataset_name="LONG",
            output_file=LONG_OUTPUT,
        )
