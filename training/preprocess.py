import json
from pathlib import Path
import numpy as np
from tokenizer.tokenizer import CharTokenizer

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT_DIR / 'data' / 'raw' / 'corpus.txt'
PROCESSED_DIR = ROOT_DIR / 'data' / 'processed'
VOCAB_PATH = ROOT_DIR / 'tokenizer' / 'vocab.json'
TRAIN_BIN = PROCESSED_DIR / 'train.bin'
VAL_BIN = PROCESSED_DIR / 'val.bin'


def load_corpus(path: Path) -> str:
    return path.read_text(encoding='utf-8')


def save_bin(tokens, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.array(tokens, dtype=np.uint16).tofile(path)


def preprocess(split: float = 0.9):
    text = load_corpus(RAW_PATH)
    tokenizer = CharTokenizer(text=text)
    tokens = tokenizer.encode(text)
    split_index = int(len(tokens) * split)
    train_tokens = tokens[:split_index]
    val_tokens = tokens[split_index:]

    save_bin(train_tokens, TRAIN_BIN)
    save_bin(val_tokens, VAL_BIN)
    tokenizer.save_vocab(VOCAB_PATH)

    print(f"Saved {len(train_tokens)} tokens to {TRAIN_BIN}")
    print(f"Saved {len(val_tokens)} tokens to {VAL_BIN}")
    print(f"Saved vocabulary with {tokenizer.vocab_size} tokens to {VOCAB_PATH}")


if __name__ == '__main__':
    preprocess()
