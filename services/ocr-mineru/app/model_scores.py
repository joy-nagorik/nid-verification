"""Scores the text MinerU's language model writes: the mean probability it gave its own tokens, line by line.

MinerU runs its language model (MinerU2.5) through llama.cpp, which returns no token probabilities, so the
Bangla it reads has no score. With the model's original weights on disk, ``enable`` makes MinerU run the
model through its transformers client instead and records, at every step, the token the model chose and its
probability. MinerU decodes greedily, so the chosen token is the most probable one. This is how the Qwen3-VL
worker scores its lines, so the two can be compared.
"""

import os
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple


class ModelLine(NamedTuple):
    """One line of the language model's answer and its score from 0 to 100."""

    text: str
    confidence: float


# The weights the model is read from, once enabled.
_weights: Path | None = None
# Lines recorded while a collection is open, from every call to the model.
_lines: list[ModelLine] | None = None
_lock = threading.Lock()

# Where the original weights come from (2.3 GB), and the files they need.
WEIGHTS_REPO = "opendatalab/MinerU2.5-Pro-2605-1.2B"
WEIGHT_FILES = ("config.json", "model.safetensors", "tokenizer.json", "preprocessor_config.json")


def weights_ready(folder: Path) -> bool:
    return all((folder / name).is_file() for name in WEIGHT_FILES)


def line_confidences(token_texts: Sequence[str], probabilities: Sequence[float]) -> list[float]:
    """Mean probability of the tokens of each line of the answer, as 0..100. A line with no tokens gets 0."""
    per_line: list[list[float]] = [[]]
    for text, probability in zip(token_texts, probabilities):
        if text.replace("\n", ""):
            per_line[-1].append(probability)
        for _ in range(text.count("\n")):
            per_line.append([])
    return [round(100 * sum(p) / len(p), 1) if p else 0.0 for p in per_line]


def model_lines(answer: str, token_texts: Sequence[str], probabilities: Sequence[float]) -> list[ModelLine]:
    """The non-empty lines of an answer, each with the score of its tokens."""
    scores = line_confidences(token_texts, probabilities)
    return [
        ModelLine(text, scores[index] if index < len(scores) else 0.0)
        for index, text in enumerate(answer.split("\n"))
        if text.strip()
    ]


class _Recorder:
    """A logits processor that keeps, for every row of the batch, the token chosen at each step and its probability.

    It sees the scores after MinerU's own processors (such as the repetition penalty), so its top token is the
    one greedy decoding picks. It leaves the scores unchanged.
    """

    def __init__(self) -> None:
        self.steps: list[tuple[list[int], list[float]]] = []

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        probability, token = scores.float().softmax(-1).max(-1)
        self.steps.append((token.tolist(), probability.tolist()))
        return scores

    def rows(self, count: int, stop_ids: set[int]) -> list[list[tuple[int, float]]]:
        """(token, probability) of each row, up to but not including the first stop token."""
        rows: list[list[tuple[int, float]]] = [[] for _ in range(count)]
        done = [False] * count
        for tokens, probabilities in self.steps:
            for row, (token, probability) in enumerate(zip(tokens, probabilities)):
                if done[row]:
                    continue
                if token in stop_ids:
                    done[row] = True
                else:
                    rows[row].append((token, probability))
        return rows


def _stop_ids(model: Any) -> set[int]:
    config = getattr(model, "generation_config", None)
    ids = getattr(config, "eos_token_id", None)
    if ids is None:
        return set()
    return {ids} if isinstance(ids, int) else set(ids)


def _score_batch(original):
    """Wraps TransformersVlmClient._predict_one_batch so each answer's lines are recorded with their scores."""

    def predict_and_score(self, image_objs, chat_prompts, sampling_params, **kwargs):
        from transformers import LogitsProcessorList

        recorder = _Recorder()
        processors = LogitsProcessorList([*kwargs.pop("logits_processor", []), recorder])
        answers = original(self, image_objs, chat_prompts, sampling_params, logits_processor=processors, **kwargs)
        skip = set(self.skip_token_ids) | set(self.processor.tokenizer.all_special_ids)
        decode = self.processor.tokenizer.decode
        found = []
        for answer, row in zip(answers, recorder.rows(len(answers), _stop_ids(self.model))):
            kept = [(token, probability) for token, probability in row if token not in skip]
            found.extend(model_lines(answer, [decode([t]) for t, _ in kept], [p for _, p in kept]))
        with _lock:
            if _lines is not None:
                _lines.extend(found)
        return answers

    predict_and_score.records_scores = True
    return predict_and_score


class _Weights:
    """Stands in for MinerU's model repository, so the transformers client loads the weights given to enable."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def ensure(self, **_: Any) -> Path:
        return self.folder


def enable(folder: Path) -> None:
    """Makes MinerU read with the transformers client from these weights and record the model's scores.

    MinerU offers no setting for that client, so the functions that choose the engine and the model folder
    are replaced in MinerU's modules, where they are looked up when the model is first created.
    """
    global _weights
    # transformers loads the weights on several threads by default, which can deadlock in safetensors (seen on
    # macOS: two threads waiting on each other for the GIL and a tensor's first read).
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    from mineru.model.vlm import runtime, selector
    from mineru_vl_utils.vlm_client.transformers_client import TransformersVlmClient

    _weights = folder
    selector.get_vlm_engine = lambda *_, **__: "transformers"
    runtime.MINERU_2_5_PRO_2605_1_2B = _Weights(folder)
    if not getattr(TransformersVlmClient._predict_one_batch, "records_scores", False):
        TransformersVlmClient._predict_one_batch = _score_batch(TransformersVlmClient._predict_one_batch)


def enabled() -> bool:
    return _weights is not None


@contextmanager
def collect() -> Iterator[list[ModelLine]]:
    """Fills the list with the lines the model writes inside the block. Not for parallel use."""
    global _lines
    found: list[ModelLine] = []
    with _lock:
        _lines = found
    try:
        yield found
    finally:
        with _lock:
            _lines = None
