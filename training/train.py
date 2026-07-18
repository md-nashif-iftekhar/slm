import os
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn import CrossEntropyLoss
from model.gpt import GPT
from model.config import Config
from tokenizer.tokenizer import CharTokenizer
from training.dataset import SequenceDataset
from training.checkpoint import save_checkpoint
from utils.seed import set_seed


def load_corpus(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def load_bin(path):
    return np.fromfile(path, dtype=np.uint16).tolist()


def train(text=None, epochs=20, batch_size=16, lr=1e-3, device=None):
    set_seed(42)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    train_bin = ROOT_DIR / 'data' / 'processed' / 'train.bin'
    val_bin = ROOT_DIR / 'data' / 'processed' / 'val.bin'
    vocab_path = ROOT_DIR / 'tokenizer' / 'vocab.json'

    if train_bin.exists() and val_bin.exists() and vocab_path.exists():
        tokenizer = CharTokenizer(vocab_path=vocab_path)
        train_data = load_bin(train_bin)
        val_data = load_bin(val_bin)
    else:
        if text is None:
            text = load_corpus(ROOT_DIR / 'data' / 'raw' / 'corpus.txt')
        tokenizer = CharTokenizer(text=text)
        data = tokenizer.encode(text)
        train_size = int(len(data) * 0.9)
        train_data = data[:train_size]
        val_data = data[train_size:]

    config = Config()
    config.vocab_size = tokenizer.vocab_size
    set_seed(42)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = CharTokenizer(text)
    config = Config()
    config.vocab_size = tokenizer.vocab_size
    data = tokenizer.encode(text)
    train_size = int(len(data) * 0.9)
    train_data = data[:train_size]
    val_data = data[train_size:]

    model = GPT(config, vocab_size=tokenizer.vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = CrossEntropyLoss()

    train_dataset = SequenceDataset(train_data, config.block_size)
    val_dataset = SequenceDataset(val_data, config.block_size)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    best_val_loss = float('inf')
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits.view(-1, logits.size(-1)), yb.view(-1))
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits.view(-1, logits.size(-1)), yb.view(-1))
                val_loss += loss.item() * xb.size(0)
                val_count += xb.size(0)

        if val_count > 0:
            val_loss /= val_count
            print(f"Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, tokenizer, os.path.join('checkpoints', f'model_step_{epoch}.pt'))
        else:
            print(f"Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_loss=skipped (no validation data)")

    save_checkpoint(model, tokenizer, os.path.join('checkpoints', 'model_final.pt'))
    tokenizer.save_vocab(ROOT_DIR / 'tokenizer' / 'vocab.json')
    return model, tokenizer


if __name__ == '__main__':
    text = load_corpus(os.path.join('data', 'raw', 'corpus.txt'))
    train(text, epochs=20, batch_size=8, lr=3e-4)
