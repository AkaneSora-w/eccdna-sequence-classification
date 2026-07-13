import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_parquet("dataset_long_with_features.parquet")

features = [
    'entropy',
    'gc_content',
    'gc_skew',
    'homopolymers',
    'circular_propensity'
]

for f in features:

    plt.figure(figsize=(6,4))

    sns.kdeplot(
        data=df,
        x=f,
        hue="label",
        common_norm=False
    )

    plt.title(f"Distribution of {f} (LONG dataset)")
    plt.tight_layout()
    plt.savefig(f"distribution_long_{f}.png", dpi=300)
    plt.close()
