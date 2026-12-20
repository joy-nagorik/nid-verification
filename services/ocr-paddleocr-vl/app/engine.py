import gc
import threading
from pathlib import Path
from typing import NamedTuple

import torch
import transformers
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessor, LogitsProcessorList

from .lines import TextLine, build_lines, line_confidences

PROMPTS = {"ocr": "OCR:", "spotting": "Spotting:"}

# From the model card: spotting reads small images better when doubled, and allows more pixels.
_SPOTTING_UPSCALE_BELOW = 1500
_SPOTTING_MAX_PIXELS = 2048 * 28 * 28


class Reading(NamedTuple):
    lines: list[TextLine]
    truncated: bool


class _RecordProbabilities(LogitsProcessor):
    """Keeps the probability of the token that greedy decoding picks at each step."""

    def __init__(self) -> None:
        self.values: list[float] = []

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        self.values.append(float(scores[0].float().softmax(-1).max()))
        return scores


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class OcrEngine:
    """Runs PaddleOCR-VL locally, one request at a time. The model can be released to free memory."""

    def __init__(self, model_id: str, revision: str, model_dir: Path, device: str, max_new_tokens: int) -> None:
        self._model_id = model_id
        self._revision = revision
        self._model_dir = model_dir
        self._max_new_tokens = max_new_tokens
        self.device = pick_device(device)
        # bfloat16 is very slow on this model on CPUs.
        self._dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self._path: str | None = None
        self._model = None
        self._processor = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._model_id.split("/")[-1]

    @property
    def version(self) -> str:
        return self._model_id.rsplit("-", 1)[-1]

    @property
    def model(self) -> str:
        device = {"mps": "Apple GPU", "cuda": "NVIDIA GPU", "cpu": "CPU"}.get(self.device, self.device)
        return f"{self.name} vision-language model, transformers {transformers.__version__} on {device}"

    @property
    def ready(self) -> bool:
        """The model files are on disk, so a request can be served."""
        return self._path is not None

    def downloaded(self) -> bool:
        """Whether the model files are on disk. Never uses the network and does not load the model."""
        try:
            self._path = snapshot_download(**self._options(), local_files_only=True)
        except OSError:
            return False
        return True

    def download(self) -> None:
        """Fetches the pinned model revision once; afterwards no network access is needed."""
        with self._lock:
            self._download()

    def load(self) -> None:
        with self._lock:
            self._load()

    def unload(self) -> None:
        """Releases the model. Waits for a running request to finish."""
        with self._lock:
            if self._model is None:
                return
            self._model = self._processor = None
            gc.collect()
            if self.device == "mps":
                torch.mps.empty_cache()
            elif self.device == "cuda":
                torch.cuda.empty_cache()

    def read(self, image: Image.Image, task: str) -> Reading:
        with self._lock:
            self._load()
            return self._generate(image, task)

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
        # The architecture is built into transformers; code shipped with the model is never run.
        self._processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self._model = (
            AutoModelForImageTextToText.from_pretrained(
                path, local_files_only=True, trust_remote_code=False, dtype=self._dtype
            )
            .to(self.device)
            .eval()
        )

    def _generate(self, image: Image.Image, task: str) -> Reading:
        width, height = image.size
        processor_options = {}
        if task == "spotting":
            if width < _SPOTTING_UPSCALE_BELOW and height < _SPOTTING_UPSCALE_BELOW:
                image = image.resize((width * 2, height * 2), Image.Resampling.LANCZOS)
            size = {
                "shortest_edge": self._processor.image_processor.size["shortest_edge"],
                "longest_edge": _SPOTTING_MAX_PIXELS,
            }
            processor_options = {"images_kwargs": {"size": size}}

        messages = [
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPTS[task]}]}
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=processor_options,
        ).to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self._dtype)

        probabilities = _RecordProbabilities()
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                # The model's own config turns the cache off, which makes generation many times slower.
                use_cache=True,
                logits_processor=LogitsProcessorList([probabilities]),
            )

        tokens = output[0][inputs["input_ids"].shape[-1] :].tolist()
        special = set(self._processor.tokenizer.all_special_ids)
        kept = [(t, p) for t, p in zip(tokens, probabilities.values) if t not in special]
        decode = self._processor.tokenizer.decode
        text = decode([t for t, _ in kept])
        confidences = line_confidences([decode([t]) for t, _ in kept], [p for _, p in kept])
        truncated = len(tokens) >= self._max_new_tokens and tokens[-1] not in special
        return Reading(build_lines(text, confidences, width, height), truncated)
