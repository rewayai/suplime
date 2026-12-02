<p align="center"><img src="https://raw.githubusercontent.com/rewayai/suplime/main/assets/logo.png" alt="SUPlime" width="280"></p>

# SUPlime speaker diarization

*SUP as in "what's up": who is speaking, and when.*

The most accurate open-weights speaker diarization we know of, on both public suites:
**15.86 macro DER on pyannote's 8-corpus benchmark** — ahead of pyannoteAI's commercial
`precision-2` (16.06) — and **20.94 across all 12 corpora**. From the research team at
[Re:WayAI](https://rewayai.ai), packaged for
[pyannote.audio](https://github.com/pyannote/pyannote-audio) 4.x.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rewayai/suplime/main/assets/results_dark.svg">
  <img src="https://raw.githubusercontent.com/rewayai/suplime/main/assets/results.svg" alt="Macro-average DER of SUPlime, SUPlime-L, DiariZen-L-s80-v2, pyannoteAI precision-2 and pyannote community-1 on the 8-corpus benchmark and on all 12 corpora" width="100%">
</picture>

Two models on one recipe: [**SUPlime**](https://huggingface.co/rewayai/suplime) on a
WavLM-Base+ backbone (114 M params) and
[**SUPlime-L**](https://huggingface.co/rewayai/suplime-large) on WavLM-Large (349 M).
SUPlime-L is the better model on meeting and conversational audio; the base model wins on
far-field and dinner-party recordings (CHiME-6, DiPCo, NOTSOFAR-1). Per-corpus numbers for
all 12 corpora are in [Results](#results) below.

## Install

```bash
pip install suplime            # pulls pyannote.audio>=4.0.7,<5
```

`pip install` does not bring FFmpeg, and pyannote.audio reads audio **files** through
torchcodec, which loads FFmpeg's shared libraries at runtime — without them the first call
raises `RuntimeError: Could not load libtorchcodec`. Install it into the same environment:

```bash
micromamba install -c conda-forge ffmpeg     # or conda/mamba; on Linux also apt install ffmpeg
```

Passing a waveform instead of a path needs no decoder at all:

```python
import soundfile as sf, torch
x, sr = sf.read("meeting.wav", dtype="float32", always_2d=True)
output = pipeline({"waveform": torch.from_numpy(x.T), "sample_rate": sr})   # (channel, time)
```

## Use

```python
import torch
from pyannote.audio import Pipeline

pipeline = Pipeline.from_pretrained("rewayai/suplime").to(torch.device("cuda"))
# the WavLM-Large variant is a drop-in replacement, same API and same threshold:
# pipeline = Pipeline.from_pretrained("rewayai/suplime-large").to(torch.device("cuda"))
output = pipeline("meeting.wav")
for turn, _, speaker in output.speaker_diarization.itertracks(yield_label=True):
    print(f"{turn.start:.2f} {turn.end:.2f} {speaker}")
```

No Hugging Face token is needed: the repository is not gated.

Or build the pipeline in Python, without the repo's `config.yaml` — useful for pointing
at local checkpoints or setting the parameters yourself:

```python
from suplime import SuplimeDiarization
pipeline = SuplimeDiarization()                       # defaults = rewayai/suplime
pipeline.instantiate(pipeline.default_parameters())   # threshold 0.72, min_cluster_size 12

L = "rewayai/suplime-large"                           # the same, for SUPlime-L
pipeline = SuplimeDiarization(segmentation={"checkpoint": L, "subfolder": "segmentation"},
                              embedding={"checkpoint": L, "subfolder": "embedding"})
```

Individual models load through the usual API:

```python
from pyannote.audio import Model
seg = Model.from_pretrained("rewayai/suplime", subfolder="segmentation")
emb = Model.from_pretrained("rewayai/suplime", subfolder="embedding")
```

Both repositories have the same layout, so every call above works with
`rewayai/suplime-large`; the embedding model is byte-identical between them.

Set `SUPLIME_FP16=0` to run the WavLM backbone in fp32 (default: fp16 autocast
on CUDA during inference — the published numbers were produced this way).

### Optional inference modes

Both options are off by default, and the published numbers do not use them. They can be combined.

**Soft same-window cannot-link penalty** (`soft_cannot_link=True`). Two speaker slots of one 10 s
window that are predicted active together for at least `cannot_link_min_overlap` seconds (default 0.1)
are different people. With this option, joining two embeddings across such a pair costs an extra
`cannot_link_penalty` (default 0.2, in the units of `clustering.threshold`) when merging, when
attaching small clusters and when assigning each window's slots. It is a cost, not a hard rule, so
clear embedding evidence still wins. The best `threshold` can move; re-tune it.

```python
pipeline = SuplimeDiarization(soft_cannot_link=True)   # penalty 0.2, min overlap 0.1 s
```

**Fast embeddings** (`fast_embeddings=`). The default pipeline runs the whole embedding network once for
every (10 s chunk, speaker slot) pair. With a 1 s step and 4 slots, every second of audio goes through
it about 40 times, which is roughly three quarters of a run. Most of that network, its convolutional
trunk, produces the same output for every speaker of a chunk; only the final attentive pooling depends on
the speaker. This option runs the trunk less often and pools each speaker from the shared output:

| `fast_embeddings` | What runs | Embeddings | Extra memory |
|---|---|---|---|
| `None` (default) | the whole network for every (chunk, speaker slot) | published | none |
| `"fast-embedd"` | the trunk once over the whole recording, in 2.08 s windows every 1.04 s; every speaker is pooled from the stitched feature map | approximate (mean cosine 0.93 to the default), so re-tune the threshold | about 0.43 GiB of GPU memory per hour of audio |

```python
pipeline = SuplimeDiarization(fast_embeddings="fast-embedd")    # fastest; threshold 0.70 in the Results below
pipeline = SuplimeDiarization(fast_embeddings="fast-embedd", soft_cannot_link=True)   # both; threshold 0.80
```

`"fast-embedd"` needs this repository's SimAM-ResNet34 embedding and 16 kHz audio (the constructor raises
otherwise). `fast_embedd_window` and `fast_embedd_step` (seconds, the step a multiple of 0.08) set the windows.
Accuracy of the combinations is in [Results](#results), speed and memory in
[Speed and memory](#speed-and-memory); `tools/speed_benchmark.py` reproduces the latter.

## Results

Diarization error rate (%), lower is better:

| Corpus (test unless noted) | **SUPlime** | **SUPlime-L** | DiariZen-L-s80-v2 | pyannoteAI precision-2 | pyannote community-1 |
|---|--:|--:|--:|--:|--:|
| AISHELL-4 | 11.55 | 11.21 | **10.1** | 11.4 | 11.7 |
| AliMeeting (far, ch1) | 14.45 | 14.55 | **10.8** | 15.2 | 20.3 |
| AMI (IHM, Mix-Headset) | 12.59 | **11.91** | 25.69 † | 12.9 | 17.0 |
| AMI (SDM) | 15.14 | 14.85 | **13.9** | 15.6 | 19.9 |
| AVA-AVD | 38.09 | **36.83** | 42.62 † | 37.1 | 44.6 |
| MSDWild (few.val) | 17.81 | 17.48 | **15.8** | 17.3 | 22.8 |
| RAMC | 10.86 | 11.10 | 11.0 | **10.5** | 20.8 |
| VoxConverse (v0.3) | 9.21 | 8.93 | 9.1 | **8.5** | 11.2 |
| **macro average (8)** | 16.21 | **15.86** | 17.38 | 16.06 | 21.04 |
| NOTSOFAR-1 (80-session split) | 20.04 | 22.70 | **18.86 †** | — | 27.67 † |
| ICSI | 22.97 | **22.77** | 26.54 † | — | 30.84 † |
| CHiME-6 | **48.11** | 48.98 | 48.39 † | — | 51.98 † |
| DiPCo | **30.44** | 30.92 | 37.56 † | — | 34.38 † |
| **macro average (12)** | **20.94** | 21.02 | 22.53 | — | 26.10 |

**With the optional modes** (see [Optional inference modes](#optional-inference-modes)). SUPlime-L,
`min_cluster_size` 12, same scoring as above; the first column is the published SUPlime-L from the table
above. The first row of the table gives the clustering threshold of each column (the distance threshold
of the agglomerative clustering, `clustering.threshold`): 0.72 is the published value, and each other
column uses the threshold chosen on the eight development corpora for that combination. CHiME-6 is on
array U06, the array behind the published number.

| Corpus (test) | Published SUPlime-L | Soft penalty | Fast-embedd | Fast-embedd + soft penalty |
|---|--:|--:|--:|--:|
| *clustering threshold* | *0.72* | *0.76* | *0.70* | *0.80* |
| AISHELL-4 | 11.21 | 10.76 | 10.28 | 12.52 |
| AliMeeting (far, ch1) | 14.55 | 13.83 | 14.79 | 13.71 |
| AMI (IHM, Mix-Headset) | 11.91 | 11.74 | 11.99 | 11.75 |
| AMI (SDM) | 14.85 | 14.82 | 15.11 | 14.95 |
| AVA-AVD | 36.83 | 36.73 | 37.58 | 36.07 |
| MSDWild (few.val) | 17.48 | 16.90 | 18.11 | 16.61 |
| RAMC | 11.10 | 11.19 | 11.12 | 11.48 |
| VoxConverse (v0.3) | 8.93 | 8.60 | 8.97 | 8.57 |
| **macro average (8)** | 15.86 | **15.57** | 16.00 | 15.71 |
| NOTSOFAR-1 (80-session split) | 22.70 | 22.91 | 23.98 | 22.54 |
| ICSI | 22.77 | 22.64 | 22.55 | 22.73 |
| CHiME-6 | 48.98 | 45.69 | 56.85 | 46.10 |
| DiPCo | 30.92 | 30.56 | 31.98 | 31.54 |
| **macro average (12)** | 21.02 | **20.53** | 21.94 | 20.71 |

The SUPlime-L column is the published one; the other columns were measured with this code and the
published `suplime-large` weights, one run each, no confidence intervals against the published numbers
(whose per-recording outputs we do not have).

* **Soft penalty.** Below the published macro at both sizes. About half of the 12-corpus gain is CHiME-6, which
  depends strongly on the threshold: at the published 0.72 the penalty gives 15.55 / 20.90 (8 / 12
  corpora), at 0.70 15.74 / 21.30, so the 8-corpus macro improves at every threshold tried and the
  12-corpus macro only at 0.72 and above.
* **Fast-embedd alone** is 0.14 above the published 8-corpus macro (16.00; 15.99 at 0.72). On 12
  corpora it is worse (21.94 at its tuned 0.70, 21.25 at 0.72), almost entirely CHiME-6 on U06 (two
  recordings, 56.85 against 48.98 published, and about 7 points between neighbouring thresholds); without
  CHiME-6 the 11-corpus macro is 18.77 against 18.48 published.
* **Fast-embedd with the soft penalty** is 0.15 (8 corpora) and 0.31 (12 corpora) below the published macro.
  The 0.80 chosen on the development corpora is not the best on the test sets (at the published 0.72: 15.50 / 20.94).
  Against our own re-run of the unmodified pipeline (paired bootstrap over recordings, 95 % interval),
  fast-embedd alone changes the 8-corpus macro by +0.04 [−0.18, +0.27] and the penalty-clustered one by +0.14
  [−0.15, +0.46]: no measurable difference. On 12 corpora fast-embedd alone is measurably worse at its tuned
  threshold (+0.57 [+0.06, +1.10], CHiME-6) but not at 0.72 (+0.09 [−0.07, +0.27]).

SUPlime-L leads the 8-corpus benchmark at 15.86 macro DER — ahead of `precision-2`
(16.06), the base model (16.21) and DiariZen-L-s80-v2 (17.38) — while across all 12 corpora
the base model takes it back by 0.06, the four extra sets being far-field and dinner-party
audio where the larger backbone does not pay off. Both beat DiariZen by ~1.5 DER on the
12-corpus average, with the largest margins on close-talk AMI and on CHiME-6 / DiPCo, while
DiariZen stays clearly better on the Mandarin meeting corpora and MSDWild. Per-corpus
hypothesis RTTMs ship with each model; the cards cover threshold behaviour and known
limitations.

**Scoring conditions.** Collar 0 s, overlapped speech scored, no oracle speaker count,
reference cropped to each corpus' UEM, one clustering threshold (0.72) everywhere. The
other systems' columns are their authors' published numbers
([DiariZen](https://github.com/BUT-FIT/DiariZen),
[pyannote](https://huggingface.co/pyannote/speaker-diarization-community-1)), except where
† marks our own re-run of their open-source pipeline, unchanged and on the same files —
and for NOTSOFAR-1 the DiariZen authors report 16.7 on a different session split.

### Speed and memory

Measured with `tools/speed_benchmark.py`: the real `SuplimeDiarization.apply` with `rewayai/suplime-large`
(threshold 0.72, batch sizes 32 / 32), one fresh process per measurement after an untimed 60 s warm-up, on
one machine (NVIDIA RTX 5090 32 GB, Intel Core Ultra 7 265KF with 20 cores, 62 GB RAM, torch 2.14) with no other
process on the GPU (the tool records this). The
input is the AMI IHM meeting IS1009a (14 min, 4 speakers) tiled end to end to 1 and 4 h, so it is an
artificial recording. Time is the whole `apply` call on audio already in memory; the number in brackets is the part of it spent
on the speaker embeddings. "Soft penalty" is `soft_cannot_link=True`, "Fast-embedd" is
`fast_embeddings="fast-embedd"`.

| Mode | 1 h of audio: total time (embeddings) | 4 h of audio: total time (embeddings) |
|---|--:|--:|
| Published pipeline (default) | 137–151 s (103–115 s) | 616–619 s (464–467 s) |
| Soft penalty | 137–152 s (103–116 s) | 618 s (466 s) |
| Fast-embedd | 39–40 s (4 s) | 167 s (17 s) |
| Fast-embedd + soft penalty | 39–40 s (4 s) | 167–168 s (17 s) |

Real-time factor (time divided by audio duration, lower is faster) at 4 h: 0.043 for the default, 0.012 for
Fast-embedd. A range is the lowest and highest of two or three runs; a single number is one run. Repeated runs of the same cell
differ by up to about 20 %, so differences smaller than that are noise (the default at 1 h took 137 s and
151 s). The clustering stage took 0.5–0.6 s at 1 h and 9–11 s at 4 h in every mode, so the soft penalty adds no
measurable time at these lengths.

Peak memory of the process. **GPU memory** is on the graphics card: "PyTorch" is what PyTorch allocated at most,
"nvidia-smi" is what the card reports for the process, including the CUDA context. **CPU RAM** is the ordinary
computer memory of the process.

| Mode | GPU memory (PyTorch / nvidia-smi), 1 h | GPU memory, 4 h | CPU RAM, 1 h | CPU RAM, 4 h |
|---|--:|--:|--:|--:|
| Published pipeline (default) | 8.3 / 10.8 GiB | 8.3 / 10.8 GiB | 2.9–4.7 GiB | 5.7–11.9 GiB |
| Soft penalty | 8.3 / 10.8 GiB | 8.3 / 10.8 GiB | 3.1–3.5 GiB | 11.8 GiB |
| Fast-embedd | 8.3 / 10.8 GiB | 8.3 / 10.8 GiB | 3.5–3.8 GiB | 11.0 GiB |
| Fast-embedd + soft penalty | 8.3 / 10.8 GiB | 8.3 / 10.8 GiB | 4.0–4.4 GiB | 11.5–11.8 GiB |

* `"fast-embedd"` is about 3.7× faster end to end (4 h: 616 s → 167 s), and its embedding stage about 27×
  faster (464 s → 17 s). After it, the WavLM segmentation is about 80 % of the run, so further speed-ups
  have to come from there.
* GPU memory does not change in the measured range: the peak is set by the WavLM segmentation. The
  `"fast-embedd"` feature map is 0.43 GiB per hour of audio and stays below that peak at 4 h; longer inputs
  were not measured.
* CPU RAM grows with the recording in every mode, to about 11–12 GiB at 4 h in most runs; the modes differ by
  less than the run-to-run variation (the same cell varied by up to 2 GiB at 1 h, and from 5.7 to 11.9 GiB
  at 4 h). The clustering, with or without
  the penalty, is quadratic in the number of embeddings.

## Architecture

* **Segmentation**: WavLM (learned mixture of all layers) → 4-layer Conformer → powerset
  classifier (4 speakers / 10 s window, up to 2 simultaneous). WavLM-Base+, 114 M params
  for SUPlime; WavLM-Large, 349 M for SUPlime-L. This is the only difference between them.
* **Embedding**: WeSpeaker SimAM-ResNet34 with attentive statistics pooling
  (`voxblink2_samresnet34_ft`, 25 M params, 256-dim). Shared, byte for byte.
* **Clustering**: agglomerative (centroid linkage), threshold 0.72, `min_cluster_size` 12,
  overlap excluded from embeddings. Shared.

## Training

The full training pipeline is released as well — corpus preparation, the augmentation setup,
the training command and the checkpoint soup — so the models can be reproduced from scratch
or trained further on your own data. Recipe and commands for both variants:
[`training/README.md`](https://github.com/rewayai/suplime/blob/main/training/README.md).

## License

Code: MIT (`src/suplime/models/samresnet.py`: Apache-2.0, ported from
[WeSpeaker](https://github.com/wenet-e2e/wespeaker)). Model weights: CC BY-NC 4.0.
Non-commercial because several training corpora (RAMC, MSDWild, AVA-AVD) are
licensed for research use only and others (AISHELL-4, AliMeeting) are share-alike;
the most restrictive terms apply to the derived model. Details in the model card. Built on pyannote.audio (MIT), WavLM (MIT) and WeSpeaker (Apache-2.0).

## Diarization is not enough?

SUPlime tells you *who* spoke and *when*. If you also want to know *what* they said,
and *who they actually are*, that is our day job: [Re:WayAI](https://rewayai.ai) is
the speech API that knows who's talking.

- Transcription in 25 European languages (40 for real-time streaming), with
  overlap-robust diarization from the same team that built SUPlime
- Voice enrollment: speakers get their real names, not `SPEAKER_03`
- Real-time streaming over WebSocket, transcript Q&A, one-click DOCX / PDF exports
- On-premise deployment, audio deleted right after processing, ISO 27001

Pay-as-you-go, 50 free hours to start, no subscription. The lime approves.
