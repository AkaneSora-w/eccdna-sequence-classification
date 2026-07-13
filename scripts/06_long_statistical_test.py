import pandas as pd
from scipy.stats import mannwhitneyu

print("Caricamento dataset LONG...")

df = pd.read_parquet("dataset_long_with_features.parquet")

features = [
    'entropy',
    'gc_content',
    'gc_skew',
    'homopolymers',
    'circular_propensity'
]

print("\nTest statistico Mann-Whitney U\n")

for f in features:

    group0 = df[df['label'] == 0][f]
    group1 = df[df['label'] == 1][f]

    stat, p = mannwhitneyu(group0, group1)

    print(f"{f:20}  p-value = {p:.2e}")
