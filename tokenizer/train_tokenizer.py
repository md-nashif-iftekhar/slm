import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tokenizer.tokenizer import CharTokenizer

if __name__ == '__main__':
    path = Path('data') / 'raw' / 'corpus.txt'
    text = path.read_text(encoding='utf-8')
    tokenizer = CharTokenizer(text)
    vocab_path = Path('tokenizer') / 'vocab.json'
    vocab_path.write_text(
        '{"vocab": ' + str(tokenizer.chars).replace("'", '"') + '}',
        encoding='utf-8'
    )
    print(f'Saved vocabulary with {tokenizer.vocab_size} characters to {vocab_path}')
