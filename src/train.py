import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from model import NRMSModel

# ---------------------------------------------------------------------------
# Dataset wrapper
# ---------------------------------------------------------------------------

class MINDDataset(Dataset):
    def __init__(self, samples, max_history=50, max_title_len=30, max_candidates=5):
        self.samples = samples
        self.max_history   = max_history
        self.max_title_len = max_title_len
        self.max_candidates = max_candidates  # 1 pos + neg_k negatives

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        pad_title = [0] * self.max_title_len

        # --- history (pad/truncate to max_history) ---
        hist = list(s['history'][-self.max_history:])
        hist_mask = [1] * len(hist) + [0] * (self.max_history - len(hist))
        while len(hist) < self.max_history:
            hist.append(pad_title)

        # --- candidates: pad to max_candidates ---
        cands  = list(s['candidates'])
        labels = list(s['labels'])

        cand_mask = [1] * len(cands) + [0] * (self.max_candidates - len(cands))
        while len(cands) < self.max_candidates:
            cands.append(pad_title)
            labels.append(0)

        return {
            'history'    : torch.tensor(hist,      dtype=torch.long),
            'candidates' : torch.tensor(cands,     dtype=torch.long),
            'labels'     : torch.tensor(labels,    dtype=torch.long),
            'hist_mask'  : torch.tensor(hist_mask, dtype=torch.long),
            'cand_mask'  : torch.tensor(cand_mask, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

BATCH_SIZE    = 64
LEARNING_RATE = 1e-4
EPOCHS        = 5
MAX_HISTORY   = 50
MAX_TITLE_LEN = 30
NUM_HEADS     = 16
HEAD_DIM      = 16

# ---------------------------------------------------------------------------
# Entry point  (call train() from a notebook or __main__ block)
# ---------------------------------------------------------------------------

def train(train_samples, embedding_matrix):
    """
    Args:
        train_samples    : list of dicts from parse_behaviors()
        embedding_matrix : np.ndarray  (vocab_size, embed_dim)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # DataLoader
    dataset      = MINDDataset(train_samples, MAX_HISTORY, MAX_TITLE_LEN)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0)

    # Model, optimiser, loss
    model     = NRMSModel(embedding_matrix, NUM_HEADS, HEAD_DIM).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    # Output directory
    os.makedirs("models", exist_ok=True)

    # Training loop
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for batch in train_loader:
            history    = batch['history'].to(device)
            candidates = batch['candidates'].to(device)
            labels     = batch['labels'].to(device)
            hist_mask  = batch['hist_mask'].to(device)

            optimizer.zero_grad()
            scores = model(history, candidates, hist_mask)

            # index 0 is always the positive candidate
            target = torch.zeros(scores.size(0), dtype=torch.long).to(device)
            loss   = criterion(scores, target)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{EPOCHS}  Loss: {avg_loss:.4f}")

        torch.save(model.state_dict(), f"models/nrms_epoch{epoch+1}.pt")

    print("Training complete.")
    return model


if __name__ == "__main__":
    # Quick smoke-test with dummy data
    import numpy as np
    dummy_emb     = np.random.randn(1000, 300).astype("float32")
    dummy_samples = [
        {"history": [[1]*30]*10, "candidates": [[2]*30]*5, "labels": [1,0,0,0,0]}
        for _ in range(128)
    ]
    train(dummy_samples, dummy_emb)
