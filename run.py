import argparse
from pathlib import Path
from training.train import train
from training.preprocess import preprocess
from inference.generate import generate
from inference.chat import chat


def main():
    parser = argparse.ArgumentParser(description='SLM project runner')
    subparsers = parser.add_subparsers(dest='command', required=True)

    preprocess_parser = subparsers.add_parser('preprocess', help='Preprocess the raw corpus into binary token files')

    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--epochs', type=int, default=20)
    train_parser.add_argument('--batch-size', type=int, default=8)
    train_parser.add_argument('--lr', type=float, default=3e-4)

    gen_parser = subparsers.add_parser('generate', help='Generate text')
    gen_parser.add_argument('--prompt', type=str, default='Artificial Intelligence')
    gen_parser.add_argument('--length', type=int, default=200)
    gen_parser.add_argument('--temperature', type=float, default=1.0)

    chat_parser = subparsers.add_parser('chat', help='Run a chat demo')
    chat_parser.add_argument('--prompt', type=str, default='Hello, how are you?')
    chat_parser.add_argument('--length', type=int, default=100)
    chat_parser.add_argument('--temperature', type=float, default=1.0)

    args = parser.parse_args()
    checkpoint_path = Path('checkpoints') / 'model_final.pt'

    if args.command == 'preprocess':
        preprocess()
    elif args.command == 'train':
        path = Path('data') / 'raw' / 'corpus.txt'
        with path.open('r', encoding='utf-8') as f:
            text = f.read()
        train(text, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    elif args.command == 'generate':
        if not checkpoint_path.exists():
            print(f"Checkpoint not found at {checkpoint_path}. Train first with `python run.py train`.")
            return
        print(generate(args.prompt, length=args.length, temperature=args.temperature, checkpoint_path=checkpoint_path))
    elif args.command == 'chat':
        if not checkpoint_path.exists():
            print(f"Checkpoint not found at {checkpoint_path}. Train first with `python run.py train`.")
            return
        chat(
            args.prompt,
            length=args.length,
            temperature=args.temperature,
            checkpoint_path=checkpoint_path,
        )


if __name__ == '__main__':
    main()
