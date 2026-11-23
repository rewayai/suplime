# MIT License
#
# Copyright (c) 2026 Re:WayAI
# Copyright (c) 2021- CNRS (constructor derived from pyannote.audio's SpeakerDiarization)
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

"""Suplime speaker diarization pipeline.

``pyannote.audio.pipelines.SpeakerDiarization`` with two differences:

* it never loads a PLDA. Upstream 4.x fetches one unconditionally from the gated
  ``pyannote/speaker-diarization-community-1`` repo even when clustering is
  agglomerative, which forces a Hugging Face token on every user; suplime ships
  agglomerative clustering only.
* its defaults are the published ``rewayai/suplime`` models and hyper-parameters,
  so ``SuplimeDiarization()`` alone is the benchmarked system.

Everything after construction (``apply``, embedding extraction, clustering,
reconstruction) is inherited unchanged, unless an opt-in mode below is enabled.
"""

from pathlib import Path
from typing import Optional, Text, Union

from pyannote.audio import Audio, Inference, Model
from pyannote.audio.pipelines.clustering import Clustering
from pyannote.audio.pipelines.speaker_diarization import SpeakerDiarization
from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding
from pyannote.audio.pipelines.utils import PipelineModel, get_model
from pyannote.pipeline.parameter import ParamDict, Uniform

from .clustering import SoftCannotLinkClustering
from .fast_embeddings import MODES as FAST_EMBEDDING_MODES
from .fast_embeddings import FastEmbedder
from .models.embedding import WeSpeakerSimAMResNet34

HF_REPO = "rewayai/suplime"


class SuplimeDiarization(SpeakerDiarization):
    """Speaker diarization with the suplime segmentation + embedding models.

    Parameters
    ----------
    segmentation, embedding : Model, str or dict, optional
        Pretrained models; default to the ``segmentation`` / ``embedding``
        subfolders of ``rewayai/suplime`` on the Hugging Face Hub.
    segmentation_step : float, optional
        Sliding-window step as a fraction of the window duration. Defaults to 0.1.
    embedding_exclude_overlap : bool, optional
        Exclude overlapping speech from embedding extraction. Defaults to True.
    clustering : {"AgglomerativeClustering", "KMeansClustering", "OracleClustering"}
        Defaults to "AgglomerativeClustering". VBx is not available (no PLDA).
    embedding_batch_size, segmentation_batch_size : int, optional
        Default to 32.
    der_variant : dict, optional
        Diarization error rate variant used for optimization. Defaults to
        ``{"collar": 0.0, "skip_overlap": False}``.
    token : str, optional
        Hugging Face token (only needed for private/gated repos).
    cache_dir : Path or str, optional
        Hugging Face cache directory.
    soft_cannot_link : bool, optional
        Opt-in. Slots of one window that are predicted active together for at least
        ``cannot_link_min_overlap`` seconds pay ``cannot_link_penalty`` to share a cluster
        (see ``suplime.clustering``). Off by default, which keeps the published behaviour.
        Only for AgglomerativeClustering; the threshold may need re-tuning.
    cannot_link_penalty, cannot_link_min_overlap : float, optional
        Penalty (in the units of ``clustering.threshold``) and overlap cut-off in seconds.
        Default to 0.2 and 0.1; only used when ``soft_cannot_link`` is set.
    fast_embeddings : {None, "fast-embedd"}, optional
        Opt-in speed-up of the embedding stage (see ``suplime.fast_embeddings``); needs the SimAM-ResNet
        embedding model. ``"fast-embedd"`` runs the heavy part of the embedding network once over the whole
        recording and pools every speaker from that shared feature map: much faster, but approximate, so
        the clustering threshold may need re-tuning, and the feature map grows with the recording (about
        0.43 GiB of device memory per hour of audio). ``None`` (default) is the published behaviour.
    fast_embedd_window, fast_embedd_step : float, optional
        ``"fast-embedd"`` only: length and stride in seconds of the windows the recording is cut into
        (``fast_embedd_step`` a multiple of 0.08). Default to 2.08 and 1.04.

    Hyper-parameters (``instantiate``)
    ----------------------------------
    segmentation.min_duration_off, clustering.method, clustering.min_cluster_size,
    clustering.threshold — see ``default_parameters()`` for the published values.
    """

    def __init__(
        self,
        segmentation: Optional[PipelineModel] = None,
        segmentation_step: float = 0.1,
        embedding: Optional[PipelineModel] = None,
        embedding_exclude_overlap: bool = True,
        clustering: str = "AgglomerativeClustering",
        embedding_batch_size: int = 32,
        segmentation_batch_size: int = 32,
        der_variant: Optional[dict] = None,
        token: Union[Text, None] = None,
        cache_dir: Union[Path, Text, None] = None,
        soft_cannot_link: bool = False,
        cannot_link_penalty: float = 0.2,
        cannot_link_min_overlap: float = 0.1,
        fast_embeddings: Optional[str] = None,
        fast_embedd_window: float = 2.08,
        fast_embedd_step: float = 1.04,
    ):
        # skip SpeakerDiarization.__init__ (it loads a PLDA unconditionally)
        super(SpeakerDiarization, self).__init__()

        if fast_embeddings is not None and fast_embeddings not in FAST_EMBEDDING_MODES:
            raise ValueError(f"fast_embeddings must be None or one of {FAST_EMBEDDING_MODES}, got {fast_embeddings!r}")
        self.fast_embeddings = fast_embeddings
        self._fast_embedder = None

        if clustering == "VBxClustering":
            raise ValueError(
                "SuplimeDiarization ships no PLDA, so VBxClustering is not available; "
                "use AgglomerativeClustering (default), KMeansClustering or OracleClustering."
            )

        if soft_cannot_link and clustering != "AgglomerativeClustering":
            raise ValueError("soft_cannot_link is only available with AgglomerativeClustering")

        if segmentation is None:
            segmentation = {"checkpoint": HF_REPO, "subfolder": "segmentation"}
        if embedding is None:
            embedding = {"checkpoint": HF_REPO, "subfolder": "embedding"}

        self.legacy = False

        self.segmentation_model = segmentation
        model: Model = get_model(segmentation, token=token, cache_dir=cache_dir)

        self.segmentation_step = segmentation_step

        self.embedding = embedding
        self.embedding_batch_size = embedding_batch_size
        self.embedding_exclude_overlap = embedding_exclude_overlap

        self.plda = None
        self._plda = None

        self.klustering = clustering

        self.der_variant = der_variant or {"collar": 0.0, "skip_overlap": False}

        segmentation_duration = model.specifications.duration
        segmentation_kwargs = dict(
            duration=segmentation_duration,
            step=self.segmentation_step * segmentation_duration,
            skip_aggregation=True,
            batch_size=segmentation_batch_size,
        )
        self._segmentation = Inference(model, **segmentation_kwargs)

        if self._segmentation.model.specifications.powerset:
            self.segmentation = ParamDict(min_duration_off=Uniform(0.0, 1.0))
        else:
            self.segmentation = ParamDict(
                threshold=Uniform(0.1, 0.9),
                min_duration_off=Uniform(0.0, 1.0),
            )

        # pyannote 3.x skipped the embedding model for OracleClustering; 4.0.7's
        # SpeakerDiarization.apply calls get_embeddings unconditionally and dereferences
        # self._embedding / self._audio, so skipping them here made OracleClustering raise
        # AttributeError on the first call. Always build them.
        self._embedding = PretrainedSpeakerEmbedding(
            self.embedding, token=token, cache_dir=cache_dir
        )
        self._audio = Audio(sample_rate=self._embedding.sample_rate, mono="downmix")
        metric = "not_applicable" if self.klustering == "OracleClustering" else self._embedding.metric

        try:
            Klustering = Clustering[clustering]
        except KeyError:
            raise ValueError(
                f"clustering must be one of [{', '.join(list(Clustering.__members__))}]"
            )
        if soft_cannot_link:
            self.clustering = SoftCannotLinkClustering(
                metric=metric, penalty=cannot_link_penalty, min_overlap=cannot_link_min_overlap
            )
        else:
            self.clustering = Klustering.value(metric=metric)

        self._expects_num_speakers = self.clustering.expects_num_clusters

        if fast_embeddings is not None:
            model = getattr(self._embedding, "model_", None)
            if not isinstance(model, WeSpeakerSimAMResNet34):
                raise ValueError("fast_embeddings needs the SimAM-ResNet34 embedding model of suplime")
            self._fast_embedder = FastEmbedder(
                model, mode=fast_embeddings, window_s=fast_embedd_window, step_s=fast_embedd_step
            )

    def get_embeddings(self, file, binary_segmentations, exclude_overlap=False, hook=None):
        """Stock pyannote embeddings, or the faster ones when ``fast_embeddings`` is set."""
        if self.fast_embeddings is None:
            return super().get_embeddings(
                file, binary_segmentations, exclude_overlap=exclude_overlap, hook=hook
            )

        # same re-use of the first trial's embeddings as pyannote's, for hyper-parameter optimisation
        if self.training:
            cache = file.get("training_cache/embeddings", dict())
            if "embeddings" in cache and (
                self._segmentation.model.specifications.powerset
                or cache["segmentation.threshold"] == self.segmentation.threshold
            ):
                return cache["embeddings"]

        if hook is not None:
            hook("embeddings", None, total=1, completed=0)
        embeddings = self._fast_embedder.embed(
            file,
            self._audio,
            binary_segmentations.data,
            binary_segmentations.sliding_window,
            self._embedding.min_num_samples,
            exclude_overlap=exclude_overlap,
        )
        if hook is not None:
            hook("embeddings", embeddings, total=1, completed=1)

        if self.training:
            file["training_cache/embeddings"] = (
                {"embeddings": embeddings}
                if self._segmentation.model.specifications.powerset
                else {"segmentation.threshold": self.segmentation.threshold, "embeddings": embeddings}
            )
        return embeddings

    def default_parameters(self):
        """Hyper-parameters the published benchmark numbers were produced with.

        Only defined for the default AgglomerativeClustering: the other clustering modes
        take different parameters entirely (KMeans and Oracle define no ``method`` or
        ``threshold``), so returning these would hand ``instantiate`` a dict it must reject.
        """
        if self.klustering != "AgglomerativeClustering":
            raise NotImplementedError(
                f"default_parameters() describes the published AgglomerativeClustering setup; "
                f"{self.klustering} takes different parameters. Instantiate it explicitly, e.g. "
                f'pipeline.instantiate({{"segmentation": {{"min_duration_off": 0.0}}, '
                f'"clustering": {{...}}}}).'
            )
        return {
            "segmentation": {"min_duration_off": 0.0},
            "clustering": {"method": "centroid", "min_cluster_size": 12, "threshold": 0.72},
        }
