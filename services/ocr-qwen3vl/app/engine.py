import gc
import threading
import time
from pathlib import Path
from typing import NamedTuple

import torch
import transformers
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessor, LogitsProcessorList

from .lines import TextLine, build_lines, line_confidences

# The model takes plain instructions. The OCR one asks for the text only, line by line, so the output can be
# parsed like the other engines' lines.
PROMPTS = {
    "ocr": (
        "Read all the text in this image. Write each line of text on its own line, exactly as it appears, in its "
        "original language and script. Do not translate, explain or add anything."
    ),
    "table": "Convert the table in this image to HTML. Output only the table.",
    "formula": "Write the formula in this image as LaTeX. Output only the formula.",
    # One side of a Bangladesh national ID card: only the fields, as "Label: value" lines with the card's own
    # labels, which is what the NID parser reads. Far fewer tokens than the whole card, so far less time.
    "nid-front": (
        "This is the front of a Bangladesh national ID card. Copy these fields exactly as printed on the card, "
        "one per line, in this format, and write nothing else:\n"
        "নাম: <name in Bangla>\n"
        "Name: <name in English>\n"
        "পিতা: <father's name>\n"
        "মাতা: <mother's name>\n"
        "Date of Birth: <date of birth>\n"
        "ID NO: <ID number>\n"
        "If the card shows স্বামী or স্ত্রী instead of পিতা, write that label. Leave out a field that is not on the "
        "card. Do not translate or correct anything."
    ),
    "nid-back": (
        "This is the back of a Bangladesh national ID card. Copy the address printed after ঠিকানা: exactly as "
        "printed, on one line, in this format, and write nothing else:\n"
        "ঠিকানা: <address>\n"
        "Do not translate or correct anything."
    ),
}
# Tasks whose answer is short and bounded: they get a low token limit, so a model that starts repeating itself
# stops early, and several of them are generated together in one batch.
SHORT_TASKS = {"nid-front": 256, "nid-back": 256}
# The largest picture of a short task: 1600 of the 32 x 32 px squares the model reads, about 1600 x 1024 px.
SHORT_TASK_PIXELS = 1600 * 32 * 32
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


class Reading(NamedTuple):
    lines: list[TextLine]
    truncated: bool
    # Time the reading took. Images generated together share their batch's time equally.
    seconds: float = 0.0


class _RecordProbabilities(LogitsProcessor):
    """Keeps the probability of the token that greedy decoding picks at each step, for every row of the batch."""

    def __init__(self) -> None:
        self._steps: list[torch.Tensor] = []

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        # Kept on the device: reading it here would make the GPU wait at every token.
        self._steps.append(scores.float().softmax(-1).amax(-1))
        return scores

    def rows(self) -> list[list[float]]:
        """One list per row: the probability at each step."""
        if not self._steps:
            return []
        return torch.stack(self._steps, dim=1).cpu().tolist()


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class OcrEngine:
    """Runs Qwen3-VL locally, one request at a time. The model can be released to free memory."""

    def __init__(
        self, model_id: str, revision: str, model_dir: Path, device: str, max_new_tokens: int, dtype: str = "bfloat16"
    ) -> None:
        self._model_id = model_id
        self._revision = revision
        self._model_dir = model_dir
        self._max_new_tokens = max_new_tokens
        self.device = pick_device(device)
        if dtype not in DTYPES:
            raise ValueError(f"Unknown dtype '{dtype}'. Use one of: {', '.join(DTYPES)}.")
        self._dtype = DTYPES[dtype]
        self._path: str | None = None
        self._model = None
        self._processor = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._model_id.split("/")[-1]

    @property
    def version(self) -> str:
        # The model has no version number, so the pinned revision identifies it.
        return self._revision[:7]

    @property
    def model(self) -> str:
        device = {"mps": "Apple GPU", "cuda": "NVIDIA GPU", "cpu": "CPU"}.get(self.device, self.device)
        return f"{self.name} vision-language model ({self._dtype}), transformers {transformers.__version__} on {device}".replace("torch.", "")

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
            return self._generate([image], [task])[0]

    def read_many(self, items: list[tuple[Image.Image, str]], batch_size: int = 4) -> list[Reading]:
        """
        Reads every image, in order. Images with a short task are generated together, up to batch_size at a
        time: a step costs about the same for several rows as for one, so the batch takes as long as its longest
        answer instead of the sum of all. The other tasks are read one at a time, as their answers can be long.
        """
        with self._lock:
            self._load()
            readings: list[Reading | None] = [None] * len(items)
            short = [i for i, (_, task) in enumerate(items) if task in SHORT_TASKS]
            for start in range(0, len(short), max(1, batch_size)):
                group = short[start : start + max(1, batch_size)]
                for i, reading in zip(group, self._generate([items[i][0] for i in group], [items[i][1] for i in group])):
                    readings[i] = reading
            for i, (image, task) in enumerate(items):
                if readings[i] is None:
                    readings[i] = self._generate([image], [task])[0]
            return readings  # type: ignore[return-value]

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

    @staticmethod
    def _processor_options(tasks: list[str]) -> dict:
        options: dict = {"padding": True} if len(tasks) > 1 else {}
        if all(task in SHORT_TASKS for task in tasks):
            # A card needs no more: a larger picture (a tall scan of both sides) is made smaller, which bounds
            # the time and memory of a row. The two numbers are areas in pixels, despite their names.
            options["images_kwargs"] = {"size": {"shortest_edge": 64 * 32 * 32, "longest_edge": SHORT_TASK_PIXELS}}
        return options

    def _generate(self, images: list[Image.Image], tasks: list[str]) -> list[Reading]:
        """One generation for all the images: each row has its own image and prompt."""
        started = time.perf_counter()
        conversations = [
            [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPTS[task]}]}]
            for image, task in zip(images, tasks, strict=True)
        ]
        tokenizer = self._processor.tokenizer
        # Rows of different length are padded on the left, so every row ends where its answer starts.
        tokenizer.padding_side = "left"
        inputs = self._processor.apply_chat_template(
            conversations if len(conversations) > 1 else conversations[0],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=self._processor_options(tasks),
        ).to(self.device)
        inputs.pop("token_type_ids", None)
        inputs["pixel_values"] = inputs["pixel_values"].to(self._dtype)

        limit = max(min(self._max_new_tokens, SHORT_TASKS.get(task, self._max_new_tokens)) for task in tasks)
        probabilities = _RecordProbabilities()
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=limit,
                do_sample=False,
                logits_processor=LogitsProcessorList([probabilities]),
            )

        prompt_length = inputs["input_ids"].shape[-1]
        special = set(tokenizer.all_special_ids)
        ends = _end_tokens(self._model, tokenizer)
        decode = tokenizer.decode
        rows = probabilities.rows()
        seconds = (time.perf_counter() - started) / len(images)
        readings = []
        for row, row_probabilities in zip(output, rows, strict=True):
            tokens = row[prompt_length:].tolist()
            # A row that finished before the others is filled with padding after its end token.
            end = next((i for i, token in enumerate(tokens) if token in ends), None)
            written = tokens if end is None else tokens[:end]
            kept = [(t, p) for t, p in zip(written, row_probabilities) if t not in special]
            text = decode([t for t, _ in kept])
            confidences = line_confidences([decode([t]) for t, _ in kept], [p for _, p in kept])
            truncated = end is None and len(tokens) >= limit
            readings.append(Reading(build_lines(text, confidences), truncated, seconds))
        return readings


def _end_tokens(model, tokenizer) -> set[int]:
    """The tokens that end an answer: the model's end tokens and the padding that follows them in a batch."""
    configured = model.generation_config.eos_token_id
    ends = set(configured if isinstance(configured, list) else [configured])
    ends.update(t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None)
    ends.discard(None)
    return ends
