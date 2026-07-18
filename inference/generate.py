import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
from model.gpt import GPT
from tokenizer.tokenizer import CharTokenizer
from model.config import Config
from training.checkpoint import load_checkpoint


def load_corpus(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def encode_prompt(prompt, tokenizer):
    encoded = []
    for ch in prompt:
        if ch in tokenizer.stoi:
            encoded.append(tokenizer.stoi[ch])
        elif ch.lower() in tokenizer.stoi:
            encoded.append(tokenizer.stoi[ch.lower()])
        elif ch.upper() in tokenizer.stoi:
            encoded.append(tokenizer.stoi[ch.upper()])
        elif ' ' in tokenizer.stoi:
            encoded.append(tokenizer.stoi[' '])
        else:
            raise KeyError(
                f"Character '{ch}' is not in the tokenizer vocabulary. "
                "Use a prompt with characters seen during training."
            )
    return encoded


def generate(prompt, length=100, temperature=1.0, checkpoint_path='checkpoints/model_final.pt'):
    vocab_path = ROOT_DIR / 'tokenizer' / 'vocab.json'
    if vocab_path.exists():
        tokenizer = CharTokenizer(vocab_path=vocab_path)
    else:
        text = load_corpus('data/raw/corpus.txt')
        tokenizer = CharTokenizer(text=text)

    config = Config()
    config.vocab_size = tokenizer.vocab_size
    model = GPT(config, vocab_size=tokenizer.vocab_size)
    checkpoint = ROOT_DIR / checkpoint_path
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint}. Train first with `python run.py train`."
        )
    load_checkpoint(model, checkpoint, tokenizer)
    model.eval()
    encoded = torch.tensor([encode_prompt(prompt, tokenizer)], dtype=torch.long)
    generated = model.generate(encoded, max_new_tokens=length, temperature=temperature)
    return tokenizer.decode(generated[0].tolist())


if __name__ == '__main__':
    print(generate('Artificial Intelligence', length=200))
