import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference.generate import generate


def chat(prompt, length=100, temperature=1.0, checkpoint_path='checkpoints/model_final.pt'):
    response = generate(
        prompt,
        length=length,
        temperature=temperature,
        checkpoint_path=checkpoint_path,
    )
    print('User:', prompt)
    print('Model:', response)


if __name__ == '__main__':
    chat('Hello, how are you?', length=100)
