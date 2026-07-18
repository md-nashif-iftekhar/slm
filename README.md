# slm-project

A minimal small language model (SLM) project structure with tokenizer, model, training, and inference modules.

## Getting started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Preprocess the raw corpus:
   ```bash
   python run.py preprocess
   ```
3. Train the model:
   ```bash
   python run.py train --epochs 20 --batch-size 8 --lr 3e-4
   ```
4. Generate text:
   ```bash
   python run.py generate --prompt "Hello world"
   ```

## Structure

- `data/raw/corpus.txt` — raw training text
- `data/processed/` — binary token datasets produced by preprocessing
- `tokenizer/` — tokenizer implementation and saved `vocab.json`
- `model/` — transformer model components and config
- `training/` — dataset, preprocessing, training, evaluation, and checkpoint logic
- `inference/` — generation and chat entrypoints
- `checkpoints/` — saved model weights
- `utils/` — helper utilities
- `run.py` — unified project launcher for preprocess, train, generate, and chat

## Preprocess raw corpus

```bash
python run.py preprocess
```

## Unified launcher

The project now uses `run.py` as the preferred entrypoint. The old direct scripts in `training/`, `inference/`, and `tokenizer/` are deprecated and may be removed in future versions.

Use `run.py` to run training, generation, or chat from a single entrypoint.

```bash
python run.py train --epochs 20 --batch-size 8 --lr 3e-4
python run.py generate --prompt "Hello world" --length 100 --temperature 1.0
python run.py chat --prompt "Hello there" --length 100 --temperature 1.0
```
