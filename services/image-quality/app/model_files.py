"""Super-resolution models: downloaded on first use from pinned commits and checked against known hashes."""

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MODEL_DIR = Path(os.getenv("QUALITY_MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))

_EDSR = "https://github.com/Saafke/EDSR_Tensorflow/raw/06c7bd65b0305c2955328f8f2721ea86c341f660/models"
_FSRCNN = "https://github.com/Saafke/FSRCNN_Tensorflow/raw/6a4812c4ef1c4f5947d79beafa32a05a6eb4a94d/models"


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str


MODELS: dict[tuple[str, int], ModelFile] = {
    ("edsr", 2): ModelFile(
        "EDSR_x2.pb", f"{_EDSR}/EDSR_x2.pb", "585623221baa070279a0d1e7e113a4c3faba0f318ca7fdd9a65d9afc0763d9b4"
    ),
    ("edsr", 3): ModelFile(
        "EDSR_x3.pb", f"{_EDSR}/EDSR_x3.pb", "3baa3740fdb8ee9c52f1a41d69fa74cb9feef0fa9bfeec24f0ee58b928068e9a"
    ),
    ("edsr", 4): ModelFile(
        "EDSR_x4.pb", f"{_EDSR}/EDSR_x4.pb", "dd35ce3cae53ecee2d16045e08a932c3e7242d641bb65cb971d123e06904347f"
    ),
    ("fsrcnn", 2): ModelFile(
        "FSRCNN_x2.pb", f"{_FSRCNN}/FSRCNN_x2.pb", "366b33f0084c7b3f2bf6724f0a2c77bca94fcec9d7b6d72389d330073b380d5c"
    ),
    ("fsrcnn", 3): ModelFile(
        "FSRCNN_x3.pb", f"{_FSRCNN}/FSRCNN_x3.pb", "efd38655a815908c6c8954db6052f128e76a735f1de657894c477d0dc0b64481"
    ),
    ("fsrcnn", 4): ModelFile(
        "FSRCNN_x4.pb", f"{_FSRCNN}/FSRCNN_x4.pb", "5c68d18db561aed8ead4ffedf1b897ea615baaf60ebf6c35f8e641f8fa4a21bf"
    ),
}


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(model: ModelFile) -> Path:
    """Returns the local path of a model, downloading it first if needed."""
    path = MODEL_DIR / model.name
    if path.exists():
        return path
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(model.url, part)
    if _sha256(part) != model.sha256:
        part.unlink()
        raise RuntimeError(f"The download of {model.name} does not match its expected hash.")
    part.replace(path)
    return path
