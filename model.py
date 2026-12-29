"""Audio branch: a causal transformer over frozen Mimi features of both channels."""

import torch
from torch import nn


class TurnModel(nn.Module):
    """Input (batch, frames, feat) for the speaker and the other channel.
    Output (batch, frames, 2) logits for the speaker: [end of turn, interruption].
    Swap the two inputs to get the other speaker's outputs.
    """

    def __init__(self, feat=512, dim=256, heads=4, layers=4, window=250, dropout=0.1):
        super().__init__()
        self.heads, self.window = heads, window  # 250 frames = 20 s at Mimi's 12.5 Hz
        self.proj = nn.Linear(2 * feat, dim)
        layer = nn.TransformerEncoderLayer(
            dim, heads, 4 * dim, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, nn.LayerNorm(dim), enable_nested_tensor=False)
        self.out = nn.Linear(dim, 2)

    def mask(self, frames, device):
        """Causal, limited to `window` past frames, with recent frames favoured (ALiBi).
        The distance bias is the only position signal, so any input length works.
        """
        i = torch.arange(frames, device=device)
        ago = i[:, None] - i[None, :]
        slopes = 2.0 ** -torch.arange(1, self.heads + 1, device=device)
        bias = -slopes[:, None, None] * ago
        return bias.masked_fill((ago < 0) | (ago >= self.window), float("-inf"))

    def forward(self, speaker, other):
        x = self.proj(torch.cat([speaker, other], dim=-1))
        mask = self.mask(x.shape[1], x.device).repeat(x.shape[0], 1, 1)
        return self.out(self.encoder(x, mask=mask))
