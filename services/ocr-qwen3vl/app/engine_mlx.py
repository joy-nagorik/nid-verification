"""
Qwen3-VL on Apple's MLX, from 8-bit weights: about half the memory of the bfloat16 model in transformers, and
faster on an Apple GPU, where generating a token is bound by reading the weights from memory. Same prompts and the
same answers as engine.OcrEngine (lines with the mean token probability as confidence). Apple Silicon only.
"""

import gc
import math
import threading
import time
from pathlib import Path

from huggingface_hub import snapshot_download
from PIL import Image

from .engine import PROMPTS, SHORT_TASK_PIXELS, SHORT_TASKS, Reading
from .lines import build_lines, line_confidences

# Stands for a token whose text arrives with a later one (a Bangla letter can take several tokens): it counts
# towards its line's confidence, but is never part of the text.
_PART = "\u200b"


class MlxOcrEngine:
    """Runs Qwen3-VL with mlx-vlm, one request at a time. The model can be released to free memory."""

    device = "mps"

    def __init__(self, model_id: str, revision: str, model_dir: Path, max_new_tokens: int) -> None:
        self._model_id = model_id
        self._revision = revision
        self._model_dir = model_dir
        self._max_new_tokens = max_new_tokens
        self._path: str | None = None
        self._model = None
        self._processor = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._model_id.split("/")[-1]

    @property
    def version(self) -> str:
        return self._revision[:7]

    @property
    def model(self) -> str:
        import mlx_vlm

        return f"{self.name} vision-language model (8-bit), mlx-vlm {mlx_vlm.__version__} on Apple GPU"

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
        with self._lock:
            self._download()

    def load(self) -> None:
        with self._lock:
            self._load()

    def unload(self) -> None:
        with self._lock:
            if self._model is None:
                return
            self._model = self._processor = None
            gc.collect()
            import mlx.core as mx

            mx.clear_cache()

    def read(self, image: Image.Image, task: str) -> Reading:
        return self.read_many([(image, task)])[0]

    def read_many(self, items: list[tuple[Image.Image, str]], batch_size: int = 4) -> list[Reading]:
        """
        Reads every image, in order, one at a time: mlx-vlm batches only images of the same size, and the views of
        a card differ. batch_size is accepted for the same call as engine.OcrEngine.
        """
        with self._lock:
            self._load()
            return [self._generate(image, task) for image, task in items]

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
        from mlx_vlm import load

        # The architecture is built into mlx-vlm; code shipped with the model is never run.
        self._model, self._processor = load(self._download(), trust_remote_code=False)

    def _generate(self, image: Image.Image, task: str) -> Reading:
        from mlx_vlm import stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template

        started = time.perf_counter()
        if task in SHORT_TASKS:
            image = _bounded(image, SHORT_TASK_PIXELS)
        limit = min(self._max_new_tokens, SHORT_TASKS.get(task, self._max_new_tokens))
        prompt = apply_chat_template(self._processor, self._model.config, PROMPTS[task], num_images=1)

        pieces: list[str] = []
        probabilities: list[float] = []
        waiting = 0
        last = None
        for last in stream_generate(
            self._model,
            self._processor,
            prompt,
            image=[image],
            max_tokens=limit,
            temperature=0.0,
            skip_special_tokens=True,
        ):
            if last.token is None or last.logprobs is None:
                continue
            probabilities.append(math.exp(float(last.logprobs[last.token].item())))
            if last.text:
                pieces.extend([_PART] * waiting + [last.text])
                waiting = 0
            else:
                waiting += 1
        pieces.extend([_PART] * waiting)

        text = "".join(pieces).replace(_PART, "")
        confidences = line_confidences(pieces, probabilities)
        truncated = last is not None and last.finish_reason == "length"
        return Reading(build_lines(text, confidences), truncated, time.perf_counter() - started)


def _bounded(image: Image.Image, pixels: int) -> Image.Image:
    """The image made smaller, keeping its shape, if it has more than this many pixels (as the transformers engine)."""
    if image.width * image.height <= pixels:
        return image
    scale = math.sqrt(pixels / (image.width * image.height))
    return image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.LANCZOS)
