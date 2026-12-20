import gc
import threading
from pathlib import Path

import easyocr
import numpy as np
import torch
from easyocr.config import (
    arabic_lang_list,
    bengali_lang_list,
    cyrillic_lang_list,
    detection_models,
    devanagari_lang_list,
    recognition_models,
)
from easyocr.utils import download_and_unzip

from .lines import Word, group_lines, merge, to_word

# EasyOCR's own order of choice, as in easyocr.Reader: a language that has its own model, then a script group.
_OWN_MODEL = (
    ("th", "gen1", "thai_g1"),
    ("ch_tra", "gen1", "zh_tra_g1"),
    ("ch_sim", "gen2", "zh_sim_g2"),
    ("ja", "gen2", "japanese_g2"),
    ("ko", "gen2", "korean_g2"),
    ("ta", "gen1", "tamil_g1"),
    ("te", "gen2", "telugu_g2"),
    ("kn", "gen2", "kannada_g2"),
)
_SCRIPT_MODEL = (
    (bengali_lang_list, "gen1", "bengali_g1"),
    (arabic_lang_list, "gen1", "arabic_g1"),
    (devanagari_lang_list, "gen1", "devanagari_g1"),
    (cyrillic_lang_list, "gen2", "cyrillic_g2"),
)


def recognizer_model(languages: tuple[str, ...]) -> dict:
    """The recognition model EasyOCR picks for these languages: its file name and download URL."""
    if list(languages) == ["en"]:
        return recognition_models["gen2"]["english_g2"]
    chosen = set(languages)
    for code, generation, name in _OWN_MODEL:
        if code in chosen:
            return recognition_models[generation][name]
    for group, generation, name in _SCRIPT_MODEL:
        if chosen & set(group):
            return recognition_models[generation][name]
    return recognition_models["gen2"]["latin_g2"]


class OcrEngine:
    """
    Keeps one EasyOCR reader per language set. Inference runs one request at a time.
    The readers can be released to free memory.
    """

    def __init__(self, model_dir: Path, gpu: bool) -> None:
        self._model_dir = model_dir
        self._gpu = gpu
        self._readers: dict[tuple[str, ...], easyocr.Reader] = {}
        # Every language set asked for so far, so a reload brings all of them back.
        self._used: set[tuple[str, ...]] = set()
        self._lock = threading.Lock()

    @property
    def version(self) -> str:
        return easyocr.__version__

    @property
    def device(self) -> str:
        return "gpu" if self._gpu else "cpu"

    @property
    def model(self) -> str:
        device = self.device.upper()
        return f"CRAFT detector + CRNN recognizer, PyTorch {torch.__version__.split('+')[0]} on {device}"

    @property
    def ready(self) -> bool:
        """The models have been downloaded, so a request can be served."""
        return bool(self._used)

    def missing(self, language_sets: list[tuple[str, ...]]) -> list[str]:
        """Model files these language sets need that are not on disk. Loads nothing."""
        files = [detection_models["craft"], *(recognizer_model(languages) for languages in language_sets)]
        names = dict.fromkeys(model["filename"] for model in files)
        return [name for name in names if not (self._model_dir / name).is_file()]

    def downloaded(self, language_sets: list[tuple[str, ...]]) -> bool:
        return not self.missing(language_sets)

    def download(self, language_sets: list[tuple[str, ...]]) -> None:
        """Fetches the missing model files without loading them."""
        self._model_dir.mkdir(parents=True, exist_ok=True)
        models = {m["filename"]: m for m in [detection_models["craft"], *map(recognizer_model, language_sets)]}
        for name in self.missing(language_sets):
            download_and_unzip(models[name]["url"], name, str(self._model_dir), verbose=False)

    def load(self, languages: tuple[str, ...]) -> None:
        """Loads the readers for these languages and for any used before."""
        with self._lock:
            for selected in {languages, *self._used}:
                self._reader(selected)

    def unload(self) -> None:
        """Releases the readers. Waits for a running request to finish."""
        with self._lock:
            if not self._readers:
                return
            self._readers.clear()
            gc.collect()
            if self._gpu:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif torch.backends.mps.is_available():
                    torch.mps.empty_cache()

    def read(self, image: np.ndarray, languages: tuple[str, ...]) -> list[Word]:
        with self._lock:
            found = self._reader(languages).readtext(image)
        words = [to_word(points, text, confidence) for points, text, confidence in found]
        return [merge(line) for line in group_lines(words)]

    def _reader(self, languages: tuple[str, ...]) -> easyocr.Reader:
        if languages not in self._readers:
            # Downloads any missing model files into model_dir on first use.
            self._model_dir.mkdir(parents=True, exist_ok=True)
            self._readers[languages] = easyocr.Reader(
                list(languages),
                gpu=self._gpu,
                model_storage_directory=str(self._model_dir),
                user_network_directory=str(self._model_dir / "user_network"),
                verbose=False,
            )
            self._used.add(languages)
        return self._readers[languages]
