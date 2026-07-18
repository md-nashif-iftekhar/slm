import torch

def save_checkpoint(model, tokenizer, path='checkpoints/model_final.pt'):
    torch.save({
        'model_state_dict': model.state_dict(),
        'tokenizer_chars': tokenizer.chars,
        'config': model.config.__dict__
    }, path)


def load_checkpoint(model, path, tokenizer):
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    tokenizer.chars = checkpoint['tokenizer_chars']
    tokenizer.stoi = {ch: i for i, ch in enumerate(tokenizer.chars)}
    tokenizer.itos = {i: ch for i, ch in enumerate(tokenizer.chars)}
    return model
