# MIT License
#
# Copyright (c) 2026 Re:WayAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Faster speaker embeddings (opt-in): run the heavy part of the embedding network less often.

Stock pyannote runs the whole embedding network once per (chunk, local speaker). Its heavy part, the
convolutional *trunk* (fbank + ``resnet.front``), gives the same output for every speaker of a chunk;
only the cheap attentive pooling differs, through its per-frame ``weights``. This module runs the trunk
less often and pools every speaker from the shared output with the model's own
``forward_embedding(x, weights=...)``. The attention softmax is multiplied by the weights and
renormalised, so pooling a zero-padded batch equals pooling each selection alone.

``SuplimeDiarization(fast_embeddings="fast-embedd")`` runs one trunk pass over the whole recording, in windows
of ``window_s`` seconds every ``step_s`` seconds (only the middle ``step_s`` of each window is kept, the
rest is context), stitched into one feature map from which every (chunk, speaker) is pooled. Approximate:
a frame's features come from its ~2 s neighbourhood, which can contain other speakers, and the fbank mean
is taken per window instead of per 10 s crop. The clustering threshold may need re-tuning.

The feature map of ``"fast-embedd"`` stays on the model's device in fp16: 5120 features x 12.5 frames per
second, about 0.43 GiB per hour of audio.
"""

import math

import numpy as np
import torch

MODES = ("fast-embedd",)
SAMPLE_RATE = 16000
FRAME_S = 0.08  # one trunk output frame per 80 ms (10 ms fbank shift x time stride 8)
# Where each trunk output frame sits in time comes from the model itself (``receptive_field_center``): frame k
# of a waveform is centred at ``model.receptive_field_center(0) / 16000 + k * FRAME_S`` seconds.
MIN_FRAMES = 2  # fewest trunk frames a (chunk, speaker) row is pooled from in fast-embedd


def pooling_weights(seg: np.ndarray, min_num_frames: int, exclude_overlap: bool) -> np.ndarray:
    """The frame mask pyannote's ``get_embeddings`` hands to the embedding model.

    seg : (chunks, frames, speakers) binary segmentation (NaN counts as silence)
    Returns the same-shaped float32 mask: a speaker's clean frames (nobody else active) when they number
    more than ``min_num_frames``, otherwise all its active frames. Without ``exclude_overlap``, all active frames.
    """
    act = np.nan_to_num(seg, nan=0.0).astype(np.float32)
    if not exclude_overlap:
        return act
    clean = act * (np.sum(act, axis=2, keepdims=True) < 2)
    use_clean = clean.sum(axis=1, keepdims=True) > min_num_frames
    return np.where(use_clean, clean, act)


class FastEmbedder:
    """Embeddings of every (chunk, local speaker) from a shared trunk.

    Parameters
    ----------
    model : WeSpeakerSimAMResNet34
        The loaded embedding model (``pipeline._embedding.model_``); it may be moved between devices later.
    mode : {"fast-embedd"}
    window_s, step_s : float
        Trunk window and stride in seconds. ``step_s`` should be a multiple of 80 ms
        (checked).
    trunk_batch : int
        Windows per trunk forward.
    pool_rows : int
        (chunk, speaker) rows per pooling call.
    """

    def __init__(
        self,
        model,
        mode: str = "fast-embedd",
        window_s: float = 2.08,
        step_s: float = 1.04,
        trunk_batch: int = 32,
        pool_rows: int = 32,
    ):
        if mode not in MODES:
            raise ValueError(f"fast_embeddings must be one of {MODES}, got {mode!r}")
        if not 0 < step_s <= window_s:
            raise ValueError("fast-embedd step must be in (0, window]")
        if abs(step_s / FRAME_S - round(step_s / FRAME_S)) > 1e-6:
            raise ValueError(f"fast-embedd step must be a multiple of {FRAME_S} s, got {step_s}")
        self.model, self.mode = model, mode
        self.window_s, self.step_s = window_s, step_s
        self.trunk_batch, self.pool_rows = trunk_batch, pool_rows
        self.stats: dict = {}
        self._check_geometry()

    def _check_geometry(self) -> None:
        """The frame constants above hold for 16 kHz, 80-bin fbank with 25 ms windows every 10 ms and a x8 time stride."""
        hp = self.model.hparams
        ok = (
            hp.sample_rate == SAMPLE_RATE
            and hp.frame_length == 25
            and hp.frame_shift == 10
            and hp.snip_edges
            and hp.fbank_centering_span is None
            and self.model.receptive_field_size(2) - self.model.receptive_field_size(1) == int(FRAME_S * SAMPLE_RATE)
            and self.model.receptive_field_center(1) - self.model.receptive_field_center(0) == int(FRAME_S * SAMPLE_RATE)
        )
        if not ok:
            raise ValueError(
                "fast_embeddings='fast-embedd' assumes 16 kHz audio, 25 ms fbank windows every 10 ms (snip_edges, global "
                "centring) and 80 ms between embedding frames; this model differs."
            )

    # ------------------------------------------------------------------ trunk
    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def frame_t0(self) -> float:
        """Centre time (s) of the first trunk output frame of a waveform, from the model's own geometry."""
        return self.model.receptive_field_center(0) / SAMPLE_RATE

    def _map_offset(self) -> float:
        """How far (in frames) the stitched map lags its nominal grid.

        Map frame ``g`` is nominally centred at ``frame_t0 + g * FRAME_S``, but it holds the window frame whose true
        centre is ``frame_t0 + (g - offset) * FRAME_S``: a window starts ``ctx`` before its kept middle part, and
        ``ctx`` is not a whole number of frames (6.5 for the default 2.08 s windows). ``file_map`` stores window
        frames this way and ``frame_index`` takes the offset back out.
        """
        ctx = int(round((self.window_s - self.step_s) / 2 * SAMPLE_RATE))
        u = -ctx / (FRAME_S * SAMPLE_RATE)
        return float(np.floor(u + 0.5 + 1e-6) - u)

    def frame_index(self, start: float, n_local: int) -> np.ndarray:
        """Map frame closest in time to each of the ``n_local`` trunk frames of a crop that starts at ``start`` seconds.

        Local frame ``i`` is centred at ``start + frame_t0 + i * FRAME_S``. With a 1 s chunk step, the chunk grid
        alternates between lining up with the map grid and sitting half a frame off it, so every other chunk is
        up to 40 ms off (a tie, resolved towards the later frame).
        """
        return np.floor(start / FRAME_S + np.arange(n_local) + self._map_offset() + 0.5 + 1e-6).astype(int)

    @property
    def dimension(self) -> int:
        return self.model.resnet.bottleneck.out_features

    @torch.no_grad()
    def _trunk(self, wav: torch.Tensor) -> torch.Tensor:
        """(batch, 1, samples) -> (batch, channel, freq, frames) front-end output."""
        wav = wav.to(self.device)
        fbank = self.model.compute_fbank(wav)  # fp32, centred per waveform like stock
        return self.model.resnet.forward_frames(fbank)

    # ------------------------------------------------------------------ entry
    @torch.no_grad()
    def embed(self, file, audio, seg: np.ndarray, sw, min_num_samples: int, exclude_overlap: bool = True) -> np.ndarray:
        """seg: (chunks, frames, speakers) binary segmentation, sw: its SlidingWindow.

        Returns (chunks, speakers, dimension) float32, NaN for speakers with no frames (inactive, or fewer
        than ``MIN_FRAMES`` trunk frames).
        """
        if seg.ndim != 3:
            raise ValueError(f"seg must be (chunks, frames, speakers), got shape {seg.shape}")
        min_num_frames = (
            math.ceil(seg.shape[1] * min_num_samples / (sw.duration * audio.sample_rate)) if exclude_overlap else -1
        )
        weights = pooling_weights(seg, min_num_frames, exclude_overlap)
        return self._embed_fast_embedd(file, audio, weights, sw)

    # --------------------------------------------------------- fast-embedd mode
    @torch.no_grad()
    def file_map(self, y: np.ndarray, sr: int = SAMPLE_RATE) -> tuple:
        """Stitched pre-pooling feature map of a recording: ((features, frames) fp16 tensor or None, n_valid_frames)."""
        step = int(round(self.step_s * sr))
        ctx = int(round((self.window_s - self.step_s) / 2 * sr))
        ctx_s = ctx / sr
        t0 = self.frame_t0
        starts = np.arange(0, len(y), step)
        n_valid = int(math.ceil(len(y) / sr / FRAME_S))
        n_tot = n_valid + int(self.window_s / FRAME_S) + 8
        fmap = filled = None
        for i in range(0, len(starts), self.trunk_batch):
            part = starts[i : i + self.trunk_batch]
            wav = np.zeros((len(part), step + 2 * ctx), np.float32)
            for j, s in enumerate(part):  # zero-padded at the file edges
                a = s - ctx
                piece = y[max(a, 0) : s + step + ctx]
                wav[j, max(-a, 0) : max(-a, 0) + len(piece)] = piece
            fr = self._trunk(torch.from_numpy(wav)[:, None])  # (b, C, F', T')
            fr = fr.reshape(fr.shape[0], -1, fr.shape[-1]).half()  # (b, C*F', T')
            if fmap is None:
                fmap = torch.zeros(fr.shape[1], n_tot, dtype=torch.float16, device=fr.device)
                filled = np.zeros(n_tot, bool)
            tk = t0 + FRAME_S * np.arange(fr.shape[-1])  # window-relative frame centres
            keep = (tk >= ctx_s - 1e-9) & (tk < ctx_s + self.step_s - 1e-9)
            keep_t = torch.from_numpy(keep).to(fr.device)
            kept = np.nonzero(keep)[0]
            for j, s in enumerate(part):
                # window frame k is centred k frames after the window start (s - ctx): map position (s - ctx) / 80 ms + k
                fi = np.clip(np.floor((s - ctx) / (FRAME_S * sr) + kept + 0.5 + 1e-6).astype(int), 0, n_tot - 1)
                fmap[:, torch.from_numpy(fi).to(fr.device)] = fr[j][:, keep_t]
                filled[fi] = True
        if fmap is None:
            return None, 0
        if not filled[0]:  # nothing is centred before the first window frame: repeat the next one
            fmap[:, 0] = fmap[:, 1]
        return fmap, n_valid

    def _rows(self, weights: np.ndarray, sw, n_valid: int):
        """(chunk, speaker, map-frame indices or None) for every speaker with at least one selected frame.

        Mirrors stock: the segmentation weights are resampled to the trunk's frame rate with nearest
        indexing (``F.interpolate(mode="nearest")``), then offset by the chunk start. ``None``: too few frames."""
        n_chunks, n_seg, n_spk = weights.shape
        n_local = self.model.num_frames(int(round(sw.duration * SAMPLE_RATE)))
        src = np.minimum((np.arange(n_local) * n_seg / n_local).astype(int), n_seg - 1)
        rows = []
        for c in range(n_chunks):
            start = sw.start + c * sw.step
            k = self.frame_index(start, n_local)  # map frame nearest in time to each chunk-local frame
            sel = weights[c][src] > 0  # (n_local, spk)
            for s in range(n_spk):
                local = np.nonzero(sel[:, s])[0]
                idx = k[local]
                idx = idx[(idx >= 0) & (idx < n_valid)]
                if len(idx) >= MIN_FRAMES:
                    rows.append((c, s, idx))
                elif len(local):
                    rows.append((c, s, None))
        return rows

    @torch.no_grad()
    def _pool(self, fmap: torch.Tensor, idx_list: list) -> np.ndarray:
        """Batched weighted pooling of ``len(idx_list)`` frame selections -> (rows, dimension)."""
        lm = max(len(i) for i in idx_list)
        ii = torch.zeros(len(idx_list), lm, dtype=torch.long)
        ww = torch.zeros(len(idx_list), lm)
        for j, idx in enumerate(idx_list):
            ii[j, : len(idx)] = torch.from_numpy(idx)
            ww[j, : len(idx)] = 1.0
        ii, ww = ii.to(fmap.device), ww.to(fmap.device)
        x = fmap[:, ii].permute(1, 0, 2).float()  # (rows, features, lm)
        return self.model.resnet.forward_embedding(x, weights=ww)[1].float().cpu().numpy()

    def _embed_fast_embedd(self, file, audio, weights: np.ndarray, sw) -> np.ndarray:
        wav, sr = audio(file)
        if sr != SAMPLE_RATE:
            raise ValueError(f"fast-embedd embeddings need {SAMPLE_RATE} Hz audio, got {sr} Hz")
        y = np.ascontiguousarray(wav[0].numpy() if wav.dim() > 1 else wav.numpy(), dtype=np.float32)
        fmap, n_valid = self.file_map(y, sr)
        n_chunks, _, n_spk = weights.shape
        out = np.full((n_chunks, n_spk, self.dimension), np.nan, np.float32)
        rows = self._rows(weights, sw, n_valid) if fmap is not None else []
        good = [r for r in rows if r[2] is not None]
        for i in range(0, len(good), self.pool_rows):
            part = good[i : i + self.pool_rows]
            emb = self._pool(fmap, [r[2] for r in part])
            for j, (c, s, _) in enumerate(part):
                out[c, s] = emb[j]
        self.stats = dict(
            mode=self.mode, n_chunks=n_chunks, n_rows=len(rows), n_nan=len(rows) - len(good),
            map_gib=0.0 if fmap is None else fmap.numel() * 2 / 2**30, window_s=self.window_s, step_s=self.step_s,
        )
        return out

    @torch.no_grad()
    def check_pooling(self, y: np.ndarray, sr: int = SAMPLE_RATE, n: int = 24) -> float:
        """Smallest cosine between batched pooling and pooling each random frame set alone (should be ~1).
        Checks the pooling tail only, not the effect of the shared trunk's context."""
        fmap, n_valid = self.file_map(y, sr)
        rng = np.random.default_rng(0)
        hi = min(n_valid, 600)
        sets = [np.sort(rng.choice(hi, size=int(rng.integers(8, min(120, hi))), replace=False)) for _ in range(n)]
        got = self._pool(fmap, sets)
        ref = np.concatenate(
            [  # the model's own unweighted pooling of exactly those frames
                self.model.resnet.forward_embedding(fmap[:, torch.from_numpy(s).to(fmap.device)][None].float())[1]
                .float().cpu().numpy()
                for s in sets
            ]
        )
        got /= np.linalg.norm(got, axis=1, keepdims=True)
        ref /= np.linalg.norm(ref, axis=1, keepdims=True)
        return float((got * ref).sum(1).min())
