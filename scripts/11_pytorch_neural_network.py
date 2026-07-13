import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score


class EccDNANet(nn.Module):
    def __init__(self, input_size):
        super(EccDNANet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 50),
            nn.ReLU(),
            nn.Linear(50, 20),
            nn.ReLU(),
            nn.Linear(20, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


def train_model(file_path, feature_cols):

    df = pd.read_parquet(file_path)

    X = df[feature_cols].values
    y = df['label'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train).view(-1, 1)

    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.FloatTensor(y_test).view(-1, 1)

    model = EccDNANet(X_train.shape[1])

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    patience = 10
    best_loss = float("inf")
    epochs_no_improve = 0
    max_epochs = 300

    loss_history = []

    print("\nTraining started...")

    for epoch in range(max_epochs):

        model.train()

        optimizer.zero_grad()

        outputs = model(X_train_t)

        loss = criterion(outputs, y_train_t)

        loss.backward()

        optimizer.step()

        loss_history.append(loss.item())

        model.eval()

        with torch.no_grad():
            val_outputs = model(X_test_t)
            val_loss = criterion(val_outputs, y_test_t).item()

        if val_loss < best_loss:

            best_loss = val_loss
            epochs_no_improve = 0

        else:

            epochs_no_improve += 1

        if epochs_no_improve >= patience:

            print(f"Early stopping at epoch {epoch+1}")

            break

    model.eval()

    with torch.no_grad():

        probs = model(X_test_t).numpy()

        preds = (probs > 0.5).astype(float)

        y_true = y_test_t.numpy()

        acc = (preds == y_true).mean()

        auc = roc_auc_score(y_true, probs)

        print(classification_report(y_true, preds))

        print(f"Accuracy: {acc:.4f}")

        print(f"ROC-AUC: {auc:.4f}")

    return loss_history, acc


print("Training SHORT dataset")

features = [
    "entropy",
    "gc_content",
    "gc_skew",
    "homopolymers",
    "circular_propensity"
]

loss_short, acc_short = train_model(
    "dataset_short_with_features.parquet",
    features
)


print("\nTraining LONG dataset")


loss_long, acc_long = train_model(
    "dataset_long_with_features.parquet",
    features
)


plt.figure(figsize=(12,6))

plt.plot(loss_short, label="Short sequences")

plt.plot(loss_long, label="Long sequences")

plt.xlabel("Epoch")

plt.ylabel("Binary Cross Entropy Loss")

plt.title("PyTorch Neural Network Training Comparison")

plt.legend()

plt.grid(True)

plt.savefig("pytorch_training_comparison.png")

print("\nSaved figure: pytorch_training_comparison.png")
