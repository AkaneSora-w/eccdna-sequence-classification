import pandas as pd
import numpy as np
import math
from collections import Counter

# ------------------------
# FEATURE FUNCTIONS
# ------------------------

def shannon_entropy(seq):
    if not seq or len(seq) < 2:
        return 0
    counts = Counter(seq)
    probs = [c/len(seq) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs)


def gc_content(seq):
    if not seq:
        return 0
    return (seq.count('G') + seq.count('C')) / len(seq)


def gc_skew(seq):
    g = seq.count('G')
    c = seq.count('C')
    return (g - c) / (g + c) if (g + c) > 0 else 0


def homopolymers(seq, k=4):
    if not seq:
        return 0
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
        return 0
    return np.mean([table.get(seq[i:i+2], 0) for i in range(len(seq)-1)])


# opzionale: come feature EXTRA
'''def max_homology(seq, max_k=20):
    if not seq or len(seq) < 15:
        return 0
    head, tail = seq[:max_k], seq[-max_k:]
    for k in range(max_k, 0, -1):
        if head[:k] == tail[-k:]:
            return k
    return 0
'''

# ------------------------
# FEATURE EXTRACTION
# ------------------------

def extract_features(input_file, output_file):

    print(f"\nCaricamento {input_file}...")
    df = pd.read_parquet(input_file)

    
    df = df[df['sequence'].str.len() > 10].copy()

    print("Estrazione feature...")

    df['entropy'] = df['sequence'].apply(shannon_entropy)

    df['gc_content'] = df['sequence'].apply(gc_content)

    df['gc_skew'] = df['sequence'].apply(gc_skew)

    df['homopolymers'] = df['sequence'].apply(
        lambda x: homopolymers(x, k=4)   
    )

    df['circular_propensity'] = df['sequence'].apply(circular_propensity)

    # 🔹 opzionale
    #df['max_homology'] = df['sequence'].apply(max_homology)

    print("\nStatistiche per label:")
    report = df.groupby('label')[[
        'entropy',
        'gc_content',
        'gc_skew',
        'homopolymers',
        'circular_propensity'
        #'max_homology'
    ]].mean()

    print(report)

    df.to_parquet(output_file)

    print(f"\nDataset salvato: {output_file}")


# ------------------------
# RUN
# ------------------------

extract_features(
    "dataset_atlas_short_hg19_clean.parquet",
    "dataset_short_with_features.parquet"
)

extract_features(
    "dataset_atlas_long_hg19_clean.parquet",
    "dataset_long_with_features.parquet"
)
