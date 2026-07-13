import pandas as pd
import math
from collections import Counter

# ------------------------
# FEATURE FUNCTIONS
# ------------------------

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
    """
    Densità normalizzata di omopolimeri di lunghezza k.
    Mantengo la stessa logica del tuo script originale.
    """
    if not seq:
        return 0.0
    count = 0
    for base in ['A', 'C', 'G', 'T']:
        count += seq.count(base * k)
    return count / len(seq)


def circular_propensity(seq, min_k=4, max_k=12):
    """
    Nuova circular propensity:
    score basato sulla micro-omologia tra testa e coda.

    Cerca il massimo k nell'intervallo [min_k, max_k]
    tale che il prefisso di lunghezza k coincida con il suffisso di lunghezza k.

    Restituisce uno score normalizzato in [0,1]:
    - 0 se non esiste alcun match
    - 1 se matcha il valore massimo max_k
    """
    if not seq:
        return 0.0

    L = len(seq)
    if L < 2 * min_k:
        return 0.0

    upper_k = min(max_k, L // 2)

    max_match = 0
    for k in range(upper_k, min_k - 1, -1):
        if seq[:k] == seq[-k:]:
            max_match = k
            break

    if max_match == 0:
        return 0.0

    return (max_match - min_k + 1) / (max_k - min_k + 1)


# ------------------------
# FEATURE EXTRACTION
# ------------------------

def extract_features(input_file, output_file):
    print(f"\nCaricamento {input_file}...")
    df = pd.read_parquet(input_file)

    if 'sequence' not in df.columns:
        raise ValueError("Colonna 'sequence' non trovata nel dataset.")

    df = df[df['sequence'].notna()].copy()
    df = df[df['sequence'].str.len() > 10].copy()

    print("Estrazione feature...")

    df['entropy'] = df['sequence'].apply(shannon_entropy)
    df['gc_content'] = df['sequence'].apply(gc_content)
    df['gc_skew'] = df['sequence'].apply(gc_skew)
    df['homopolymers'] = df['sequence'].apply(lambda x: homopolymers(x, k=4))
    df['circular_propensity'] = df['sequence'].apply(
        lambda x: circular_propensity(x, min_k=4, max_k=12)
    )

    print("\nStatistiche per label:")
    report = df.groupby('label')[
        ['entropy', 'gc_content', 'gc_skew', 'homopolymers', 'circular_propensity']
    ].mean()
    print(report)

    df.to_parquet(output_file, index=False)
    print(f"\nDataset salvato: {output_file}")


# ------------------------
# RUN
# ------------------------

extract_features(
    "dataset_atlas_short_hg19_clean.parquet",
    #"dataset_short_with_features.parquet"
    "dataset_short_with_new_circ_prop.parquet"
)

extract_features(
    "dataset_atlas_long_hg19_clean.parquet",
    #"dataset_long_with_features.parquet"
    "dataset_long_with_new_circ_prop.parquet"
)
