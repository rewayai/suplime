#!/usr/bin/env python
"""Time and memory of one real ``SuplimeDiarization.apply`` call.

    python tools/speed_benchmark.py meeting.wav --hours 1 --fast-embeddings fast-embedd --soft-penalty

The recording is tiled end to end (and cut) to the requested length, so one short meeting is enough to
measure a 4 h or 8 h input; speaker count and turn structure then repeat, which is not a real 8 h meeting.
Run one process per measurement: the model is loaded and a short untimed warm-up ``apply`` is run first,
then the timed call. Prints one JSON object with

  total_s, rtf (total / audio), segmentation_s, embeddings_s, clustering_s, rest_s,
  cuda_peak_allocated_gib / cuda_peak_reserved_gib (PyTorch), gpu_process_peak_gib (nvidia-smi, includes
  the CUDA context), host_rss_peak_gib (all in GiB = 2**30 bytes), and foreign_gpu_processes: any other process seen on the GPU. If that
  list is not empty the timing is not reliable.

Defaults are the published SUPlime-L setup: ``rewayai/suplime-large``, threshold 0.72, min cluster size 12,
batch sizes 32 / 32. A GPU is required.
"""
import argparse
import gc
import json
import os
import subprocess
import threading
import time

import numpy as np
import soundfile as sf
import torch

from suplime import SuplimeDiarization

SR = 16000


def nvidia_smi(*query):
    try:
        out = subprocess.run(["nvidia-smi", *query, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


class GpuSampler(threading.Thread):
    """Samples nvidia-smi twice a second: this process' memory peak, and any other process using the GPU."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop, self.peak_mb, self.foreign = threading.Event(), 0, set()

    def run(self):
        me = str(os.getpid())
        while not self.stop.is_set():
            for line in nvidia_smi("--query-compute-apps=pid,used_memory").splitlines():
                pid, mem = [x.strip() for x in line.split(",")]
                if pid == me:
                    self.peak_mb = max(self.peak_mb, int(mem))
                else:
                    self.foreign.add(pid)
            self.stop.wait(0.5)


def host_rss_peak_gib():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 2**20
    return float("nan")


def load(path, seconds):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        import torchaudio

        y = torchaudio.functional.resample(torch.from_numpy(y), sr, SR).numpy()
    y = np.tile(y, int(np.ceil(seconds * SR / len(y))))[: int(seconds * SR)]
    return {"waveform": torch.from_numpy(np.ascontiguousarray(y))[None], "sample_rate": SR, "uri": "benchmark"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", help="any recording; tiled to the requested length")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--model", default="rewayai/suplime-large", help="Hub repo with segmentation/ and embedding/ subfolders")
    ap.add_argument("--fast-embeddings", choices=["none", "fast-embedd"], default="none")
    ap.add_argument("--soft-penalty", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.72)
    ap.add_argument("--min-cluster-size", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32, help="segmentation and embedding batch size")
    ap.add_argument("--warmup-seconds", type=float, default=60.0)
    ap.add_argument("--out", help="also write the JSON here")
    a = ap.parse_args()
    assert torch.cuda.is_available(), "a CUDA GPU is required"

    pipe = SuplimeDiarization(
        segmentation={"checkpoint": a.model, "subfolder": "segmentation"},
        embedding={"checkpoint": a.model, "subfolder": "embedding"},
        segmentation_batch_size=a.batch_size, embedding_batch_size=a.batch_size,
        soft_cannot_link=a.soft_penalty,
        fast_embeddings=None if a.fast_embeddings == "none" else a.fast_embeddings,
    )
    pipe.instantiate({"segmentation": {"min_duration_off": 0.0},
                      "clustering": {"method": "centroid", "min_cluster_size": a.min_cluster_size, "threshold": a.threshold}})
    pipe.to(torch.device("cuda"))

    pipe(load(a.audio, a.warmup_seconds))  # untimed warm-up: CUDA kernels, allocator, cuDNN
    stages = {}

    def timed(name, fn):
        def inner(*args, **kwargs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                torch.cuda.synchronize()
                stages[name] = stages.get(name, 0.0) + time.perf_counter() - t0
        return inner

    pipe.get_segmentations = timed("segmentation_s", pipe.get_segmentations)
    pipe.get_embeddings = timed("embeddings_s", pipe.get_embeddings)
    clustering_cls = type(pipe.clustering)
    original_call = clustering_cls.__call__
    clustering_cls.__call__ = lambda self, *args, **kwargs: timed("clustering_s", lambda: original_call(self, *args, **kwargs))()

    file = load(a.audio, a.hours * 3600)
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(3)
    sampler = GpuSampler()
    sampler.start()
    try:  # reset the host peak so it covers the timed call only (Linux)
        open("/proc/self/clear_refs", "w").write("5\n")
    except OSError:
        pass
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pipe(file)
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    sampler.stop.set()

    result = dict(
        audio_hours=a.hours, fast_embeddings=a.fast_embeddings, soft_penalty=a.soft_penalty, model=a.model,
        gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        total_s=round(total, 1), rtf=round(total / (a.hours * 3600), 4),
        **{k: round(stages.get(k, 0.0), 1) for k in ("segmentation_s", "embeddings_s", "clustering_s")},
        cuda_peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        cuda_peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2),
        gpu_process_peak_gib=round(sampler.peak_mb / 1024, 2), host_rss_peak_gib=round(host_rss_peak_gib(), 2),
        foreign_gpu_processes=sorted(sampler.foreign),
    )
    result["rest_s"] = round(total - sum(result[k] for k in ("segmentation_s", "embeddings_s", "clustering_s")), 1)
    print(json.dumps(result))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
