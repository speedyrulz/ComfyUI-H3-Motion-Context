"""The singing taken out of a song, for H3 Music Video.

A MelBand RoFormer (Kimberley Jensen's vocal model): the STFT is cut into 60
mel-spaced, overlapping bands, attention runs along time and then across the
bands six times over, and each band's head gives a complex mask. The settings
below are the ones of that one checkpoint; mv_models pins the file.

The network follows lucidrains/BS-RoFormer (mel_band_roformer.py), rewritten
here without its extra packages, under its licence:

    MIT License

    Copyright (c) 2023 Phil Wang

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the "Software"),
    to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense,
    and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
    FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.

torch is imported only when a song is separated.
"""

import logging
import math
import os

import numpy as np

RATE = 44100
CHUNK = 352800          # 8 s, what the model was trained on
STEP = CHUNK // 2       # 50% overlap
N_FFT = 2048
HOP = 441
BANDS = 60
CHANNELS = 2
DIM = 384
DEPTH = 6
HEADS = 8
DIM_HEAD = 64
MASK_DEPTH = 2


# ------------------------------------------------------------- mel bands

def _to_mel(hz):
    """Slaney's scale: straight below 1 kHz, logarithmic above."""
    step = math.log(6.4) / 27.0
    hz = np.asarray(hz, np.float64)
    return np.where(hz >= 1000.0,
                    15.0 + np.log(np.maximum(hz, 1000.0) / 1000.0) / step,
                    hz * 3.0 / 200.0)


def _to_hz(mel):
    step = math.log(6.4) / 27.0
    mel = np.asarray(mel, np.float64)
    return np.where(mel >= 15.0, 1000.0 * np.exp(step * (mel - 15.0)),
                    mel * 200.0 / 3.0)


def mel_filters(rate, n_fft, n_mels):
    """Triangular mel filters with slaney's area norm, (n_mels, bins): the
    filterbank librosa makes by default."""
    freqs = np.arange(n_fft // 2 + 1) * rate / float(n_fft)
    edges = _to_hz(np.linspace(0.0, float(_to_mel(rate / 2.0)), n_mels + 2))
    widths = np.diff(edges)
    ramps = edges[:, None] - freqs[None, :]
    up = -ramps[:-2] / widths[:-1, None]
    down = ramps[2:] / widths[1:, None]
    fb = np.maximum(0.0, np.minimum(up, down))
    return fb * (2.0 / (edges[2:] - edges[:-2]))[:, None]


def bands():
    """For each of the 60 bands, the STFT bins it covers."""
    weights = mel_filters(RATE, N_FFT, BANDS)
    # the model was trained with the first and last bin counted in
    weights[0, 0] = 1.0
    weights[-1, -1] = 1.0
    covers = weights > 0
    if not covers.any(axis=0).all():
        raise RuntimeError("[Music Video] The mel bands leave bins out.")
    return [np.flatnonzero(row) for row in covers]


def _indices():
    """(the band features' places in the stereo spectrum, the width of each
    band in real numbers, in how many bands each place is). The spectrum is
    frequency first, then channel: bin 0 left, bin 0 right, bin 1 left ..."""
    per_band = bands()
    places = np.concatenate([(f[:, None] * CHANNELS
                              + np.arange(CHANNELS)).reshape(-1)
                             for f in per_band])
    widths = [2 * CHANNELS * len(f) for f in per_band]      # real and imaginary
    count = np.bincount(places, minlength=(N_FFT // 2 + 1) * CHANNELS)
    return places, widths, count


# ----------------------------------------------------------------- network

def _network():
    """The model, untrained. The class names and nesting give the checkpoint's
    own key names."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class RMSNorm(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.scale = dim ** 0.5
            self.gamma = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            unit = F.normalize(x.float(), dim=-1).to(x.dtype)
            return unit * self.scale * self.gamma

    class RotaryEmbedding(nn.Module):
        def __init__(self, dim):
            super().__init__()
            freqs = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
            self.freqs = nn.Parameter(freqs, requires_grad=False)

        def forward(self, x):
            """x: (..., positions, dim); pairs of values turn by the angle
            of their position."""
            place = torch.arange(x.shape[-2], device=x.device).float()
            angle = torch.outer(place, self.freqs.float())
            angle = angle.repeat_interleave(2, dim=-1)
            turned = torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1)
            turned = turned.flatten(-2)
            return (x * angle.cos().to(x.dtype)
                    + turned * angle.sin().to(x.dtype))

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            inner = HEADS * DIM_HEAD
            self.rotary_embed = RotaryEmbedding(DIM_HEAD)
            self.norm = RMSNorm(DIM)
            self.to_qkv = nn.Linear(DIM, inner * 3, bias=False)
            self.to_gates = nn.Linear(DIM, HEADS)
            self.to_out = nn.Sequential(nn.Linear(inner, DIM, bias=False),
                                        nn.Identity())

        def forward(self, x):
            x = self.norm(x)
            b, n, _ = x.shape
            qkv = self.to_qkv(x).view(b, n, 3, HEADS, DIM_HEAD)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            out = F.scaled_dot_product_attention(
                self.rotary_embed(q), self.rotary_embed(k), v)
            gates = self.to_gates(x).permute(0, 2, 1).unsqueeze(-1).sigmoid()
            out = (out * gates).transpose(1, 2).reshape(b, n, HEADS * DIM_HEAD)
            return self.to_out(out)

    class FeedForward(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(RMSNorm(DIM), nn.Linear(DIM, DIM * 4),
                                     nn.GELU(), nn.Identity(),
                                     nn.Linear(DIM * 4, DIM), nn.Identity())

        def forward(self, x):
            return self.net(x)

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(
                [nn.ModuleList([Attention(), FeedForward()])])
            self.norm = RMSNorm(DIM)

        def forward(self, x):
            for attention, ff in self.layers:
                x = attention(x) + x
                x = ff(x) + x
            return self.norm(x)

    class BandSplit(nn.Module):
        def __init__(self, widths):
            super().__init__()
            self.widths = widths
            self.to_features = nn.ModuleList(
                [nn.Sequential(RMSNorm(w), nn.Linear(w, DIM)) for w in widths])

        def forward(self, x):
            return torch.stack(
                [net(part) for part, net in
                 zip(x.split(self.widths, dim=-1), self.to_features)], dim=-2)

    class MaskEstimator(nn.Module):
        def __init__(self, widths):
            super().__init__()
            self.to_freqs = nn.ModuleList()
            for width in widths:
                sizes = [DIM] + [DIM * 4] * MASK_DEPTH + [width * 2]
                mlp = []
                for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
                    mlp.append(nn.Linear(a, b))
                    if i < len(sizes) - 2:
                        mlp.append(nn.Tanh())
                self.to_freqs.append(
                    nn.Sequential(nn.Sequential(*mlp), nn.GLU(dim=-1)))

        def forward(self, x):
            return torch.cat([net(x[..., i, :])
                              for i, net in enumerate(self.to_freqs)], dim=-1)

    class MelBandRoformer(nn.Module):
        def __init__(self):
            super().__init__()
            places, widths, count = _indices()
            self.register_buffer("places", torch.from_numpy(places).long(),
                                 persistent=False)
            self.register_buffer(
                "count", torch.from_numpy(count).float().clamp(min=1e-8),
                persistent=False)
            self.band_split = BandSplit(widths)
            self.layers = nn.ModuleList(
                [nn.ModuleList([Transformer(), Transformer()])
                 for _ in range(DEPTH)])
            self.mask_estimators = nn.ModuleList([MaskEstimator(widths)])

        def spectrum(self, audio):
            """(channels, samples) -> complex (bins * channels, frames)."""
            window = torch.hann_window(N_FFT, device=audio.device)
            spec = torch.stft(audio, N_FFT, HOP, N_FFT, window=window,
                              return_complex=True)          # (c, bins, t)
            return spec.permute(1, 0, 2).reshape(-1, spec.shape[-1])

        def audio(self, spec, length):
            window = torch.hann_window(N_FFT, device=spec.device)
            spec = spec.reshape(-1, CHANNELS, spec.shape[-1]).permute(1, 0, 2)
            return torch.istft(spec, N_FFT, HOP, N_FFT, window=window,
                               length=length)

        def mask(self, spec):
            """The complex mask for a spectrum, same shape."""
            x = torch.view_as_real(spec)[self.places]       # (places, t, 2)
            x = x.permute(1, 0, 2).reshape(1, spec.shape[-1], -1)
            if x.device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    masks = self._estimate(x)
            else:
                masks = self._estimate(x)
            masks = masks.float().reshape(spec.shape[-1], -1, 2)
            masks = masks.permute(1, 0, 2).contiguous()     # (places, t, 2)
            total = torch.zeros((spec.shape[0], spec.shape[1], 2),
                                device=spec.device)
            total.index_add_(0, self.places, masks)
            return torch.view_as_complex(total / self.count[:, None, None])

        def _estimate(self, x):
            x = self.band_split(x)                  # (b, t, bands, dim)
            b, t, f, d = x.shape
            for over_time, over_bands in self.layers:
                y = x.permute(0, 2, 1, 3).reshape(b * f, t, d)
                y = over_time(y).reshape(b, f, t, d).permute(0, 2, 1, 3)
                x = over_bands(y.reshape(b * t, f, d)).reshape(b, t, f, d)
            return self.mask_estimators[0](x)

        def forward(self, audio):
            """(2, samples) of the mix -> (2, samples) of the voice."""
            spec = self.spectrum(audio)
            return self.audio(spec * self.mask(spec), audio.shape[-1])

    return MelBandRoformer()


def load(directory, device="cpu"):
    """The model with its weights, ready to run. strict=True: a file that is
    not this model is refused."""
    from safetensors.torch import load_file
    model = _network()
    model.load_state_dict(
        load_file(os.path.join(directory, "model.safetensors")), strict=True)
    return model.eval().to(device)


# ------------------------------------------------------------- whole songs

def overlap_add(audio, run, chunk=CHUNK, step=STEP, report=None, check=None):
    """`run` (a chunk of (channels, chunk) float32 in, the same shape out)
    over a signal of any length, in half-overlapping chunks cross-faded
    together. The result has exactly the input's length."""
    n = audio.shape[-1]
    if n == 0:
        return audio.copy()
    edge = chunk - step
    length = max(chunk, n + 2 * edge)
    length = chunk + int(math.ceil((length - chunk) / float(step))) * step
    padded = np.zeros((audio.shape[0], length), np.float32)
    # mirrored ends, so the first and last seconds are not on a chunk's edge
    mirrored = np.pad(audio, ((0, 0), (edge, edge)),
                      mode="reflect" if n > 1 else "constant")
    padded[:, :mirrored.shape[1]] = mirrored
    fade = (np.sin(np.pi * (np.arange(chunk) + 0.5) / chunk) ** 2).astype(
        np.float32)
    out = np.zeros_like(padded)
    weight = np.zeros(length, np.float32)
    starts = range(0, length - chunk + 1, step)
    for i, a in enumerate(starts):
        if check:
            check()
        if report:
            report(i / float(len(starts)),
                   "Separating the vocals: part %d of %d" % (i + 1, len(starts)))
        out[:, a:a + chunk] += run(padded[:, a:a + chunk]) * fade
        weight[a:a + chunk] += fade
    return out[:, edge:edge + n] / np.maximum(weight[edge:edge + n], 1e-8)


def separate(wave, rate, device="cpu", report=None, check=None):
    """The vocals of `wave`, float32 (2, samples) at `rate`, at the same rate
    and exactly the same length."""
    import torch
    from . import mv_audio, mv_models
    wave = np.nan_to_num(np.asarray(wave, np.float32))
    if wave.ndim == 1:
        wave = wave[None]
    if wave.shape[0] == 1:
        wave = np.repeat(wave, CHANNELS, axis=0)
    wave = wave[:CHANNELS]
    n = wave.shape[1]
    if n == 0:
        return wave.copy()
    directory = mv_models.path("vocals")
    device = torch.device(device)
    mix = mv_audio.resample(wave, rate, RATE)
    if check:
        check()
    if report:
        report(0.0, "Loading the vocal separator")
    model = None
    try:
        mv_models.make_room(4 * 1024 ** 3, device)
        model = load(directory, device)

        def run(part):
            with torch.inference_mode():
                x = torch.from_numpy(np.ascontiguousarray(part)).to(device)
                return model(x).cpu().numpy()

        voice = overlap_add(mix, run, report=report, check=check)
    finally:
        del model
        mv_models.release()
    if not np.isfinite(voice).all():
        logging.warning("[Music Video] the separator gave broken samples")
        voice = np.nan_to_num(voice, nan=0.0, posinf=0.0, neginf=0.0)
    if report:
        report(1.0, "Vocals separated")
    return mv_audio.resample(voice, RATE, rate, n)
