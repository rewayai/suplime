"""Fast embeddings (``fast_embeddings="fast-embedd"``). CPU only, randomly initialised model, no checkpoints."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pyannote.audio import Audio
from pyannote.audio.pipelines.speaker_diarization import SpeakerDiarization
from pyannote.core import SlidingWindow
from pyannote.pipeline import Pipeline as BasePipeline

from suplime import SuplimeDiarization
from suplime.fast_embeddings import FastEmbedder, pooling_weights
from suplime.models.embedding import WeSpeakerSimAMResNet34

SR = 16000


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = WeSpeakerSimAMResNet34()
    # random BatchNorm statistics, so eval mode is not an identity
    for mod in m.modules():
        if isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
            mod.running_mean.normal_(0, 0.1)
            mod.running_var.uniform_(0.5, 1.5)
    return m.eval()


def make_file(seconds):
    y = (np.random.default_rng(0).standard_normal(int(seconds * SR)) * 0.1).astype(np.float32)
    return {"waveform": torch.from_numpy(y)[None], "sample_rate": SR, "uri": "synthetic"}, y


@pytest.fixture(scope="module")
def case():
    file, y = make_file(15)
    sw = SlidingWindow(start=0.0, duration=5.0, step=2.5)
    seg = (np.random.default_rng(1).random((5, 50, 3)) > 0.45).astype(np.float32)
    seg[2, :, 1] = 0.0  # one silent slot
    return Audio(sample_rate=SR, mono="downmix"), file, sw, seg, y


def stock(model, audio, file, sw, seg, min_num_samples, exclude_overlap=True):
    """What pyannote's ``get_embeddings`` computes: the whole model per (chunk, speaker)."""
    n_chunks, n_frames, n_spk = seg.shape
    min_num_frames = int(np.ceil(n_frames * min_num_samples / (sw.duration * SR))) if exclude_overlap else -1
    w = pooling_weights(seg, min_num_frames, exclude_overlap)
    out = np.empty((n_chunks, n_spk, 256), np.float32)
    with torch.no_grad():
        for c in range(n_chunks):
            wav, _ = audio.crop(file, sw[c], mode="pad")
            for s in range(n_spk):
                out[c, s] = model(wav[None], weights=torch.from_numpy(w[c, :, s])[None]).numpy()[0]
    return out


def test_pooling_weights_follow_pyannote_rule():
    seg = np.zeros((1, 10, 2), np.float32)
    seg[0, :6, 0] = 1  # speaker 0: frames 0-5
    seg[0, 4:9, 1] = 1  # speaker 1: frames 4-8, overlapping 4-5
    w = pooling_weights(seg, min_num_frames=2, exclude_overlap=True)
    assert w[0, :, 0].tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]  # 4 clean frames > 2: clean only
    assert w[0, :, 1].tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1, 0]  # 3 clean frames > 2
    w = pooling_weights(seg, min_num_frames=3, exclude_overlap=True)
    assert w[0, :, 1].tolist() == seg[0, :, 1].tolist()  # 3 clean frames, not more than 3: all active frames
    assert pooling_weights(seg, 2, exclude_overlap=False).tolist() == seg.tolist()


# ------------------------------------------------------------------------------------------ fast-embedd mode
def test_fast_embedd_batched_pooling_matches_single(model, case):
    *_, y = case
    assert FastEmbedder(model, "fast-embedd", trunk_batch=4).check_pooling(y, SR) > 0.9999


def test_fast_embedd_output(model, case):
    audio, file, sw, seg, _ = case
    emb = FastEmbedder(model, "fast-embedd", trunk_batch=4, pool_rows=4)
    out = emb.embed(file, audio, seg, sw, 4000)
    assert out.shape == (5, 3, 256) and out.dtype == np.float32
    assert np.isnan(out[2, 1]).all()  # a silent slot has no embedding
    active = seg.sum(1) > 4
    assert np.isfinite(out[active]).all()
    assert emb.stats["n_nan"] == 0 and emb.stats["map_gib"] > 0
    # an approximation of stock, but in the same ballpark
    ref = stock(model, audio, file, sw, seg, 4000)
    a, b = out[active], ref[active]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    assert cos.mean() > 0.5


def test_fast_embedd_feature_map_covers_the_file(model, case):
    *_, y = case
    fmap, n_valid = FastEmbedder(model, "fast-embedd", trunk_batch=4).file_map(y, SR)
    assert n_valid == int(np.ceil(15 / 0.08))
    assert bool((fmap[:, :n_valid].float().abs().sum(0) > 0).all())  # every frame of the recording is filled


def test_fast_embedd_audio_shorter_than_one_window(model):
    audio = Audio(sample_rate=SR, mono="downmix")
    file, _ = make_file(1.5)  # shorter than the 2.08 s trunk window and than one 5 s chunk
    sw = SlidingWindow(start=0.0, duration=5.0, step=2.5)
    seg = np.ones((1, 50, 2), np.float32)
    seg[0, :, 1] = 0
    out = FastEmbedder(model, "fast-embedd").embed(file, audio, seg, sw, 4000)
    assert out.shape == (1, 2, 256)
    assert np.isfinite(out[0, 0]).all() and np.isnan(out[0, 1]).all()


def _speechlike(seconds, seed=0):
    """Noise whose spectrum and loudness change every 250 ms, so neighbouring trunk frames differ."""
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(int(seconds / 0.25)):
        n = int(0.25 * SR)
        spec = np.fft.rfft(rng.standard_normal(n)) * np.exp(-np.arange(n // 2 + 1) / rng.uniform(50, 800))
        x = np.fft.irfft(spec, n)
        parts.append(x / (np.abs(x).max() + 1e-9) * rng.uniform(0.02, 0.5))
    return np.concatenate(parts).astype(np.float32)


@pytest.mark.parametrize("start", [1.0, 2.0, 3.0, 4.0])
def test_fast_embedd_map_frames_line_up_with_the_stock_crop(model, start):
    # the map frame picked for each frame of a crop must be the one that holds (nearly) the same features
    y = _speechlike(14)
    embedder = FastEmbedder(model, "fast-embedd", trunk_batch=4)
    fmap, _ = embedder.file_map(y, SR)
    fmap = fmap.float()
    with torch.no_grad():
        crop = torch.from_numpy(y[int(start * SR) : int((start + 5) * SR)])[None, None]
        frames = model.resnet.forward_frames(model.compute_fbank(crop))[0]
    frames = frames.reshape(-1, frames.shape[-1])
    idx = embedder.frame_index(start, frames.shape[-1])

    def mean_cosine(shift):
        i = np.arange(8, frames.shape[-1] - 8)
        return torch.nn.functional.cosine_similarity(frames[:, i], fmap[:, idx[i] + shift], dim=0).mean().item()

    chosen, neighbours = mean_cosine(0), [mean_cosine(-1), mean_cosine(1)]
    if start % 2 == 1:  # chunk grid on the map grid: the nearest frame is the right one
        assert chosen > 0.97 and chosen > max(neighbours)
    else:  # half a frame off: a tie between two frames, never a worse one
        assert chosen > 0.94 and chosen >= min(neighbours)


def test_fast_embedd_step_must_be_a_multiple_of_the_frame(model):
    with pytest.raises(ValueError, match="multiple"):
        FastEmbedder(model, "fast-embedd", window_s=2.0, step_s=1.0)


def test_fast_embedd_without_chunks(model, case):
    audio, file, sw, _, _ = case
    out = FastEmbedder(model, "fast-embedd").embed(file, audio, np.zeros((0, 50, 3), np.float32), sw, 4000)
    assert out.shape == (0, 3, 256)


def test_fast_embedd_without_speech(model, case):
    audio, file, sw, _, _ = case
    out = FastEmbedder(model, "fast-embedd").embed(file, audio, np.zeros((5, 50, 3), np.float32), sw, 4000)
    assert out.shape == (5, 3, 256) and np.isnan(out).all()


def test_fast_embedd_rejects_other_sample_rates(model, case):
    _, file, sw, seg, _ = case
    with pytest.raises(ValueError, match="16000"):
        FastEmbedder(model, "fast-embedd").embed(file, Audio(sample_rate=8000, mono="downmix"), seg, sw, 4000)


def test_fast_embedd_rejects_other_fbank_geometry():
    other = WeSpeakerSimAMResNet34(frame_shift=20)
    with pytest.raises(ValueError, match="fast-embedd"):
        FastEmbedder(other, "fast-embedd")


def test_invalid_arguments(model):
    with pytest.raises(ValueError, match="fast_embeddings"):
        SuplimeDiarization(fast_embeddings="bogus")
    with pytest.raises(ValueError, match="fast_embeddings"):
        FastEmbedder(model, "nope")
    with pytest.raises(ValueError, match="step"):
        FastEmbedder(model, "fast-embedd", window_s=1.0, step_s=2.0)


# ------------------------------------------------------------------------------------------------ pipeline
def bare_pipeline(fast_embeddings, embedder=None):
    """A SuplimeDiarization without models: just what ``get_embeddings`` reads."""
    p = object.__new__(SuplimeDiarization)
    BasePipeline.__init__(p)
    p.fast_embeddings, p._fast_embedder = fast_embeddings, embedder
    p._embedding = SimpleNamespace(min_num_samples=4000)
    p._audio = "audio"
    return p


def test_default_pipeline_uses_pyannotes_embeddings(monkeypatch):
    calls = []
    monkeypatch.setattr(SpeakerDiarization, "get_embeddings", lambda self, *a, **k: calls.append((a, k)) or "stock")
    assert bare_pipeline(None).get_embeddings("file", "seg", exclude_overlap=True) == "stock"
    assert calls == [(("file", "seg"), {"exclude_overlap": True, "hook": None})]


def test_fast_pipeline_delegates_to_the_embedder(monkeypatch):
    monkeypatch.setattr(SpeakerDiarization, "get_embeddings", lambda *a, **k: pytest.fail("stock path used"))
    seen = {}

    class Embedder:
        def embed(self, *args, **kwargs):
            seen["args"], seen["kwargs"] = args, kwargs
            return "fast"

    seg = SimpleNamespace(data=np.zeros((2, 5, 3)), sliding_window="sw")
    hooks = []
    out = bare_pipeline("fast-embedd", Embedder()).get_embeddings(
        "file", seg, exclude_overlap=True, hook=lambda *a, **k: hooks.append(k.get("completed"))
    )
    assert out == "fast"
    assert seen["args"][0] == "file" and seen["args"][1] == "audio" and seen["args"][3] == "sw" and seen["args"][4] == 4000
    assert seen["kwargs"] == {"exclude_overlap": True}
    assert hooks == [0, 1]


# ---- constructor wiring (random-init segmentation model, stubbed embedding: no checkpoints) ----
def _pipeline(monkeypatch, embedding_model, **kwargs):
    import torchaudio
    from pyannote.audio.core.task import Problem, Resolution, Specifications

    from suplime import pipeline
    from suplime.models import SuplimeSegmentation

    seg = SuplimeSegmentation(wav2vec=dict(torchaudio.pipelines.WAVLM_BASE_PLUS._params))
    seg.specifications = Specifications(
        problem=Problem.MONO_LABEL_CLASSIFICATION,
        resolution=Resolution.FRAME,
        duration=10.0,
        classes=["speaker#1", "speaker#2", "speaker#3", "speaker#4"],
        powerset_max_classes=2,
        permutation_invariant=True,
    )
    seg.build()

    class Stub:
        sample_rate, metric = SR, "cosine"

        def __init__(self, *args, **kw):
            if embedding_model is not None:
                self.model_ = embedding_model

    monkeypatch.setattr(pipeline, "PretrainedSpeakerEmbedding", Stub)
    return SuplimeDiarization(segmentation=seg, embedding="stub", **kwargs)


def test_pipeline_option_builds_the_embedder_and_default_is_untouched(monkeypatch, model):
    assert _pipeline(monkeypatch, model)._fast_embedder is None
    p = _pipeline(monkeypatch, model, fast_embeddings="fast-embedd", fast_embedd_window=3.04, fast_embedd_step=2.0, soft_cannot_link=True)
    assert p._fast_embedder.mode == "fast-embedd" and p._fast_embedder.model is model
    assert (p._fast_embedder.window_s, p._fast_embedder.step_s) == (3.04, 2.0)
    assert p.default_parameters()["clustering"]["threshold"] == 0.72  # published hyper-parameters unchanged


def test_pipeline_option_needs_the_simam_embedding(monkeypatch):
    with pytest.raises(ValueError, match="SimAM"):
        _pipeline(monkeypatch, None, fast_embeddings="fast-embedd")
