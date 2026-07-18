import os
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
from torch.nn import CrossEntropyLoss
from tokenizer.tokenizer import CharTokenizer
from model.gpt import GPT
from model.config import Config
from training.dataset import SequenceDataset
from torch.utils.data import DataLoader


def load_corpus(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def evaluate(model, tokenizer, text, block_size, batch_size=16, device=None):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    data = tokenizer.encode(text)
    val_dataset = SequenceDataset(data, block_size)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    criterion = CrossEntropyLoss()
    model.to(device)
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits.view(-1, logits.size(-1)), yb.view(-1))
            total_loss += loss.item() * xb.size(0)
            total_count += xb.size(0)
    return total_loss / total_count if total_count > 0 else float('nan')


if __name__ == '__main__':
    text = load_corpus(os.path.join('data', 'raw', 'corpus.txt'))
    tokenizer = CharTokenizer(text)
    config = Config()
    config.vocab_size = tokenizer.vocab_size
    model = GPT(config, vocab_size=tokenizer.vocab_size)
    os.makedirs('checkpoints', exist_ok=True)
    checkpoint_path = os.path.join('checkpoints', 'model_final.pt')
    if os.path.exists(checkpoint_path):
        from training.checkpoint import load_checkpoint
        load_checkpoint(model, checkpoint_path, tokenizer)
        print('Perplexity:', evaluate(model, tokenizer, text, config.block_size))
    else:
        print('Checkpoint not found:', checkpoint_path)
