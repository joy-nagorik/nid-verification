"""Runs Chandra OCR 2 on the CPU through the chandra library's own code, or on an Apple GPU through MLX if asked."""

import gc
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

from chandra.model.schema import BatchInputItem
from chandra.model.util import scale_to_fit
from chandra.prompts import PROMPT_MAPPING
from huggingface_hub import snapshot_download
from PIL import Image

from .lines import TextLine, Token, build_lines

# The layout prompt also returns where each block is.
PROMPT_TYPE = "ocr_layout"

# Pinned, so an upstream change cannot alter behaviour unnoticed.
DEFAULT_MODELS = {
    # A third-party 8-bit conversion: the original weights need more memory than a 16 GB Mac can spare.
    "mlx": ("jwindle47/chandra-ocr-2-8bit-mlx", "13039308ea7ac53b29559eb2d500e33217cfab06"),
    "hf": ("datalab-to/chandra-ocr-2", "af93b47dba1b47b6640c86ccf487ed2260ab9a09"),
}


class Reading(NamedTuple):
    lines: list[TextLine]
    truncated: bool


def pick_backend(requested: str) -> str:
    if requested != "auto":
        if requested not in DEFAULT_MODELS:
            raise ValueError(f"Unknown backend '{requested}'. Use auto, mlx or hf.")
        return requested
    # The transformers backend, which this service keeps on the CPU. MLX always uses the Apple GPU.
    return "hf"


class OcrEngine:
    """Runs one request at a time. The model can be released to free memory."""

    def __init__(self, backend: str, model_id: str, revision: str, model_dir: Path, max_new_tokens: int) -> None:
        self.backend = backend
        self._model_id = model_id
        self._revision = revision
        self._model_dir = model_dir
        self._max_new_tokens = max_new_tokens
        self._path: str | None = None
        self._model = None
        self._processor = None
        # MLX ties a model to the thread that loaded it, so all model work runs on this one thread.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chandra")

    @property
    def version(self) -> str:
        return "2"

    @property
    def device(self) -> str:
        return "mps" if self.backend == "mlx" else "cpu"

    @property
    def model(self) -> str:
        runtime = "MLX on Apple GPU" if self.backend == "mlx" else "transformers on CPU"
        return f"{self._model_id.split('/')[-1]} vision-language model, {runtime}"

    @property
    def ready(self) -> bool:
        """The model files are on disk, so a request can be served."""
        return self._path is not None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def downloaded(self) -> bool:
        """Whether the model files are on disk. Never uses the network and does not load the model."""
        try:
            self._path = snapshot_download(**self._options(), local_files_only=True)
        except OSError:
            return False
        return True

    def download(self) -> None:
        """Fetches the pinned model revision once; afterwards no network access is needed."""
        self._worker.submit(self._download).result()

    def load(self) -> None:
        self._worker.submit(self._load).result()

    def unload(self) -> None:
        """Releases the model, after any running request."""
        self._worker.submit(self._unload).result()

    def read(self, image: Image.Image) -> Reading:
        return self._worker.submit(self._read, image).result()

    def _download(self) -> str:
        if self._path is None:
            options = self._options()
            try:
                self._path = snapshot_download(**options, local_files_only=True)
            except OSError:
                self._path = snapshot_download(**options)
        return self._path

    def _options(self) -> dict:
        return {"repo_id": self._model_id, "revision": self._revision, "cache_dir": str(self._model_dir)}

    def _load(self) -> None:
        if self._model is not None:
            return
        path = self._download()
        if self.backend == "mlx":
            from mlx_vlm import load

            self._model, self._processor = load(path, trust_remote_code=False)
        else:
            from chandra.model.hf import load_model
            from chandra.settings import settings

            settings.MODEL_CHECKPOINT = path
            # Otherwise chandra picks CUDA or the Apple GPU when there is one.
            settings.TORCH_DEVICE = "cpu"
            self._model = load_model()

    def _unload(self) -> None:
        if self._model is None:
            return
        self._model = self._processor = None
        gc.collect()
        if self.backend == "mlx":
            import mlx.core as mx

            mx.clear_cache()
        else:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()

    def _read(self, image: Image.Image) -> Reading:
        self._load()
        raw, tokens, truncated = (self._generate_mlx if self.backend == "mlx" else self._generate_hf)(image)
        return Reading(build_lines(raw, image, tokens), truncated)

    def _generate_mlx(self, image: Image.Image) -> tuple[str, list[Token], bool]:
        from mlx_vlm import stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template

        prompt = apply_chat_template(
            self._processor, self._model.config, PROMPT_MAPPING[PROMPT_TYPE], num_images=1
        )
        tokens: list[Token] = []
        waiting: list[float] = []
        last = None
        for last in stream_generate(
            self._model,
            self._processor,
            prompt,
            image=[scale_to_fit(image)],
            max_tokens=self._max_new_tokens,
            temperature=0.0,
            enable_thinking=False,
            skip_special_tokens=True,
        ):
            if last.logprobs is not None and last.token is not None:
                waiting.append(math.exp(last.logprobs[last.token].item()))
            # A character can span several tokens; its text arrives with the last of them.
            if last.text:
                tokens.append(Token(last.text, sum(waiting) / len(waiting) if waiting else None))
                waiting = []
        truncated = last is not None and last.finish_reason == "length"
        return "".join(t.text for t in tokens), tokens, truncated

    def _generate_hf(self, image: Image.Image) -> tuple[str, list[Token], bool]:
        from chandra.model.hf import generate_hf

        batch = [BatchInputItem(image=image, prompt_type=PROMPT_TYPE)]
        result = generate_hf(batch, self._model, max_output_tokens=self._max_new_tokens)[0]
        # The library does not report token probabilities.
        return result.raw, [], result.token_count >= self._max_new_tokens
