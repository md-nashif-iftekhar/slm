import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_heads, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=n_embd,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )

    def forward(self, x):
        out, _ = self.attn(x, x, x)
        return out
