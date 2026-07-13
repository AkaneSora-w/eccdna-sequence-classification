import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

df = pd.read_parquet("dataset_long_with_features.parquet")

features = [
    'entropy',
    'gc_content',
    'gc_skew',
    'homopolymers',
    'circular_propensity'
]

X = df[features]
y = df['label']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(6,5))

plt.scatter(
    X_pca[y==0,0],
    X_pca[y==0,1],
    alpha=0.3,
    label="negative"
)

plt.scatter(
    X_pca[y==1,0],
    X_pca[y==1,1],
    alpha=0.3,
    label="eccDNA"
)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA - LONG dataset")
plt.legend()

plt.tight_layout()
plt.savefig("pca_long_dataset.png", dpi=300)

