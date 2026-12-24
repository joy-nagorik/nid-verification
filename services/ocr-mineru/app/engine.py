"""Runs the MinerU document parser on one image, entirely in memory."""

import gc
import io
import os
import threading
from pathlib import Path
from importlib import metadata

from mineru.backend.analyze import doc_analyze
from mineru.model.download import download_model_repo, verify_model_repo
from mineru.model.registry import model_repos_for_tier
from mineru.model.runtime.hybrid import AtomModelSingleton, HybridLocalModelContextSingleton
from mineru.model.vlm.runtime import shutdown_cached_models
from mineru.parser.tier import effort_for_tier
from PIL import Image, ImageDraw
import torch
from docvortex.document.pdf import PDFDocument

from . import model_scores, scores
from .lines import TextLine, build_lines

# "flash" only extracts text that is already stored in a PDF, so it cannot read an image.
TIERS = ("basic", "standard", "advanced")
DEVICES = ("auto", "cpu")


def use_cpu_only() -> None:
    """Keeps every MinerU model off the GPU, as on a server without one.

    MINERU_DEVICE_MODE covers the PyTorch models, and MINERU_LLAMA_CPP_BACKEND the text model on Linux and
    Windows. On macOS MinerU always gives the text model to Metal, so the engine is also told to put none of
    its layers on the GPU.
    """
    os.environ["MINERU_DEVICE_MODE"] = "cpu"
    os.environ["MINERU_LLAMA_CPP_BACKEND"] = "cpu"
    import mineru_llama_cpp

    if getattr(mineru_llama_cpp.Engine, "cpu_only", False):
        return

    class CpuEngine(mineru_llama_cpp.Engine):
        cpu_only = True

        def __init__(self, *args, **kwargs) -> None:
            kwargs["n_gpu_layers"] = 0
            super().__init__(*args, **kwargs)

    # MinerU imports Engine from the module when it creates the model, so it picks this one up.
    mineru_llama_cpp.Engine = CpuEngine


class OcrEngine:
    """Parses one request at a time. The models can be released to free memory."""

    def __init__(self, tier: str, device: str = "auto", model_weights: Path | None = None) -> None:
        """model_weights: a folder with the language model's original weights. When given, the model runs through
        transformers instead of llama.cpp, and the lines it reads are scored by its token probabilities."""
        if tier not in TIERS:
            raise ValueError(f"Unknown tier '{tier}'. Use one of: {', '.join(TIERS)}.")
        if device not in DEVICES:
            raise ValueError(f"Unknown device '{device}'. Use one of: {', '.join(DEVICES)}.")
        if device == "cpu":
            use_cpu_only()
        self.tier = tier
        self.device = device
        self.model_weights = model_weights
        if model_weights is not None and tier != "basic":
            model_scores.enable(model_weights)
        self._ready = False
        self._loaded = False
        self._lock = threading.Lock()

    @property
    def version(self) -> str:
        return metadata.version("mineru")

    @property
    def runs_on(self) -> str:
        """"cpu", or the GPU that "auto" lets MinerU use."""
        if self.device == "cpu":
            return "cpu"
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"

    @property
    def model(self) -> str:
        where = ", CPU only" if self.device == "cpu" else ""
        scored = ", language model scored" if model_scores.enabled() else ""
        return f"MinerU document parser, {self.tier} tier{where}{scored}"

    @property
    def ready(self) -> bool:
        """The model files are on disk, so a request can be served."""
        return self._ready

    @property
    def loaded(self) -> bool:
        return self._loaded

    def downloaded(self) -> bool:
        """Whether the model files are on disk. Never uses the network and does not load the models."""
        self._ready = all(verify_model_repo(repo).ready for repo in self._repos()) and self._weights_ready()
        return self._ready

    def _weights_ready(self) -> bool:
        return not model_scores.enabled() or model_scores.weights_ready(self.model_weights)

    def download(self) -> None:
        """Fetches any missing model files; afterwards no network access is needed."""
        for repo in self._repos():
            download_model_repo(repo, reuse_ready=True)
        if not self._weights_ready():
            from huggingface_hub import snapshot_download

            snapshot_download(model_scores.WEIGHTS_REPO, local_dir=self.model_weights)
        self._ready = True

    def _repos(self) -> tuple:
        # "advanced" uses the same models as "standard".
        return model_repos_for_tier("basic" if self.tier == "basic" else "standard")

    def load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            # MinerU creates its models when first used, so parse a small page with some text on it.
            page = Image.new("RGB", (640, 200), "white")
            ImageDraw.Draw(page).text((40, 70), "Warm up 1234567890", fill="black", font_size=40)
            self._read(page)

    def unload(self) -> None:
        """Releases the models. Waits for a running request to finish."""
        with self._lock:
            if not self._loaded:
                return
            shutdown_cached_models()
            # MinerU offers no public call that releases its smaller models.
            AtomModelSingleton._models.clear()
            HybridLocalModelContextSingleton._models.clear()
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._loaded = False

    def read(self, image: Image.Image) -> list[TextLine]:
        with self._lock:
            return self._read(image)

    def _read(self, image: Image.Image) -> list[TextLine]:
        with scores.collect() as read_by_ocr, model_scores.collect() as written:
            blocks = self._analyze(image, self.tier)
            if self.tier != "basic":
                # The OCR model alone reads the page as well; its scores are kept for the lines where it read
                # the same text. The language model's own scores, when recorded, cover the rest.
                self._analyze(image, "basic")
        return build_lines(blocks, *image.size, read_by_ocr, written)

    def _analyze(self, image: Image.Image, tier: str) -> list[dict]:
        """Returns the blocks found on the image."""
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        result, _ = doc_analyze(
            PDFDocument.from_image(buffer.getvalue()).bytes,
            effort=effort_for_tier(tier),
            parse_mode="ocr",
            # Describing pictures is slow and adds nothing to the printed text.
            image_analysis=False,
        )
        self._loaded = True
        return [block for page in result.model_dump(exclude_none=True)["pages"] for block in page["blocks"]]
