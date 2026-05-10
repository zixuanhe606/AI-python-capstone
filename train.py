"""
train.py - Train a small sentiment classifier from scratch.

This script demonstrates the full PyTorch training skeleton taught in class:
    1. Forward pass    ->  y_pred = model(x)
    2. Compute loss    ->  loss = loss_fn(y_pred, y)
    3. Zero gradients  ->  optimizer.zero_grad()
    4. Backpropagation ->  loss.backward()
    5. Optimizer step  ->  optimizer.step()

Dataset: Stanford Sentiment Treebank (SST-2) - the same dataset that
DistilBERT-SST2 was fine-tuned on, which makes the head-to-head comparison
in the Streamlit app fair.

Output:
    my_model.pt           (PyTorch weights)
    tfidf_vectorizer.pkl  (text -> vector mapping, needed at inference)

Both files are loaded by app.py at runtime.
"""

import pickle
import time

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer


# ------------------------------------------------------------------
# 1. Load SST-2 from Hugging Face
# ------------------------------------------------------------------
print("Loading SST-2 dataset...")
sst2 = load_dataset("glue", "sst2")

# Sub-sample so the script runs in under a minute on CPU.
N_TRAIN, N_TEST = 5000, 1000
train_texts = sst2["train"]["sentence"][:N_TRAIN]
train_labels = sst2["train"]["label"][:N_TRAIN]
test_texts = sst2["validation"]["sentence"][:N_TEST]
test_labels = sst2["validation"]["label"][:N_TEST]
print(f"  Train: {len(train_texts)}   Test: {len(test_texts)}")


# ------------------------------------------------------------------
# 2. Text -> fixed-length numeric vectors via TF-IDF
#    (Each input becomes a 2000-dim vector of word/bigram weights.)
# ------------------------------------------------------------------
print("Vectorising text with TF-IDF (top 2000 features)...")
vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), lowercase=True)
X_train = vectorizer.fit_transform(train_texts).toarray().astype(np.float32)
X_test = vectorizer.transform(test_texts).toarray().astype(np.float32)
y_train = np.array(train_labels, dtype=np.float32)
y_test = np.array(test_labels, dtype=np.float32)

# Convert to PyTorch tensors. .unsqueeze(1) turns (n,) into (n,1) - same
# trick used in Lec 11 / Lec 12 of the course.
X_train_t = torch.from_numpy(X_train)
y_train_t = torch.from_numpy(y_train).unsqueeze(1)
X_test_t = torch.from_numpy(X_test)
y_test_t = torch.from_numpy(y_test).unsqueeze(1)


# ------------------------------------------------------------------
# 3. Define the model - a small MLP
#    This is exactly the "stacked logistic regression" picture from Lec 9.
# ------------------------------------------------------------------
class SentimentMLP(nn.Module):
    def __init__(self, input_dim=2000, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),         # input -> first hidden layer
            nn.ReLU(),                                # Lec 9: ReLU activation
            nn.Dropout(0.3),                          # Lec 22: regularisation
            nn.Linear(hidden_dim, hidden_dim // 2),   # second hidden layer
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),            # output layer (one logit)
        )

    def forward(self, x):
        # Sigmoid maps the final logit to a probability in [0, 1].
        return torch.sigmoid(self.net(x))


model = SentimentMLP(input_dim=X_train.shape[1])
print(f"\nModel:\n{model}")


# ------------------------------------------------------------------
# 4. Loss function + optimiser
# ------------------------------------------------------------------
loss_fn = nn.BCELoss()                                    # Binary cross-entropy (Lec 9)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)


# ------------------------------------------------------------------
# 5. Training loop - THE FIVE-STEP SKELETON
# ------------------------------------------------------------------
N_EPOCHS, BATCH_SIZE = 30, 64
n = X_train_t.shape[0]

print(f"\nTraining for {N_EPOCHS} epochs, batch size {BATCH_SIZE}...")
start = time.time()

for epoch in range(N_EPOCHS):
    model.train()
    perm = torch.randperm(n)              # shuffle each epoch (Lec 22)
    epoch_loss = 0.0

    for i in range(0, n, BATCH_SIZE):
        idx = perm[i : i + BATCH_SIZE]
        xb, yb = X_train_t[idx], y_train_t[idx]

        # ----- THE FIVE STEPS FROM CLASS -----
        y_pred = model(xb)                # 1. forward
        loss = loss_fn(y_pred, yb)        # 2. loss
        optimizer.zero_grad()             # 3. zero gradients
        loss.backward()                   # 4. back-prop
        optimizer.step()                  # 5. update weights
        # --------------------------------------

        epoch_loss += loss.item() * xb.shape[0]

    # Print accuracy every 5 epochs
    if (epoch + 1) % 5 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            train_acc = ((model(X_train_t) > 0.5).float() == y_train_t).float().mean().item()
            test_acc = ((model(X_test_t) > 0.5).float() == y_test_t).float().mean().item()
        print(
            f"  Epoch {epoch+1:3d} | loss={epoch_loss/n:.4f} | "
            f"train acc={train_acc*100:.1f}% | test acc={test_acc*100:.1f}%"
        )

print(f"\nTraining done in {time.time() - start:.1f} s")


# ------------------------------------------------------------------
# 6. Save model + vectoriser  (both are needed at inference time)
# ------------------------------------------------------------------
torch.save(
    {
        "state_dict": model.state_dict(),
        "input_dim": X_train.shape[1],
        "hidden_dim": 64,
    },
    "my_model.pt",
)
with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nSaved: my_model.pt, tfidf_vectorizer.pkl")
