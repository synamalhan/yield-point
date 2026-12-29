"""Frozen Mimi encoder, streamed: 24 kHz mono audio -> (frames, 512) at 12.5 Hz."""

import torch
import torchaudio
from transformers import MimiModel
from transformers.models.mimi.modeling_mimi import MimiConv1dPaddingCache

SAMPLE_RATE = 24000
FRAME = 1920  # samples per 80 ms feature frame
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def load_mimi(device=DEVICE):
    return MimiModel.from_pretrained("kyutai/mimi").eval().to(device)


def padding_cache(mimi):
    """Same construction as MimiModel.encode uses when streaming."""
    layers = [mimi.encoder.get_submodule(n) for n in mimi.encoder._mimiconv1d_layer_names] + [mimi.downsample]
    return MimiConv1dPaddingCache(
        num_layers=len(layers),
        per_layer_padding=[x.padding_total for x in layers],
        per_layer_padding_mode=[x.pad_mode for x in layers],
        per_layer_in_channels=[x.in_channels for x in layers],
    )


@torch.no_grad()
def encode(mimi, wav, sample_rate, chunk_frames=125):
    """wav: 1D float array. Encodes chunk by chunk with cached state, as live serving would."""
    wav = torch.as_tensor(wav, dtype=torch.float32)
    # shortcut: the offline resampler looks under 1 ms ahead; use a causal one for serving.
    wav = torchaudio.functional.resample(wav, sample_rate, SAMPLE_RATE)
    wav = wav[: len(wav) // FRAME * FRAME].to(mimi.device)
    padding, past, out = padding_cache(mimi), None, []
    for chunk in wav.split(chunk_frames * FRAME):
        x = mimi.encoder(chunk[None, None], padding_cache=padding)
        hidden = mimi.encoder_transformer(x.transpose(1, 2), past_key_values=past, use_cache=True)
        past = hidden.past_key_values
        out.append(mimi.downsample(hidden.last_hidden_state.transpose(1, 2), padding_cache=padding)[0].T.cpu())
    return torch.cat(out)
