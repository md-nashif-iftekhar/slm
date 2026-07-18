import json
from pathlib import Path


class CharTokenizer:
    def __init__(self, text=None, vocab_path=None):
        if vocab_path is not None:
            self.load_vocab(vocab_path)
        elif text is not None:
            self.chars = sorted(list(set(text)))
            self.stoi = {ch: i for i, ch in enumerate(self.chars)}
            self.itos = {i: ch for i, ch in enumerate(self.chars)}
            self.vocab_size = len(self.chars)
        else:
            raise ValueError('Either text or vocab_path must be provided to CharTokenizer.')

    def save_vocab(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8') as f:
            json.dump({'vocab': self.chars}, f, ensure_ascii=False, indent=2)

    def load_vocab(self, path):
        path = Path(path)
        with path.open('r', encoding='utf-8') as f:
            data = json.load(f)
        self.chars = data['vocab']
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    def encode(self, text):
        return [self.stoi[ch] for ch in text]

    def decode(self, tokens):
        return ''.join(self.itos[t] for t in tokens)
