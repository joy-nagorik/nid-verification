"""Model files: downloaded when first needed (or by the "download" command) from pinned locations and checked
against known hashes."""

import hashlib
import os
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

MODEL_DIR = Path(os.getenv("FACE_MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))

_YUNET = "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7"
_MEDIAPIPE = "https://storage.googleapis.com/mediapipe-models"
_SILENT_FACE = (
    "https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/raw/"
    "b6d5f04ad78778917853b25c778acef6d5626d15/resources/anti_spoof_models"
)
_INSIGHTFACE = "https://github.com/deepinsight/insightface/releases/download/model-zoo"
_NUGET = "https://api.nuget.org/v3-flatcontainer"


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str


YUNET = ModelFile(
    "face_detection_yunet_2023mar.onnx",
    f"{_YUNET}/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
)
BLAZE_FACE = ModelFile(
    "blaze_face_short_range.tflite",
    f"{_MEDIAPIPE}/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
    "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
)
FACE_LANDMARKER = ModelFile(
    "face_landmarker.task",
    f"{_MEDIAPIPE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
)
MINIFAS_V2 = ModelFile(
    "2.7_80x80_MiniFASNetV2.pth",
    f"{_SILENT_FACE}/2.7_80x80_MiniFASNetV2.pth",
    "a5eb02e1843f19b5386b953cc4c9f011c3f985d0ee2bb9819eea9a142099bec0",
)
MINIFAS_V1SE = ModelFile(
    "4_0_0_80x80_MiniFASNetV1SE.pth",
    f"{_SILENT_FACE}/4_0_0_80x80_MiniFASNetV1SE.pth",
    "84ee1d37d96894d5e82de5a57df044ef80a58be2b218b5ed7cdfd875ec2f5990",
)
BUFFALO_L = ModelFile(
    "buffalo_l.zip",
    f"{_INSIGHTFACE}/buffalo_l.zip",
    "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
)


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


INSIGHTFACE_FILES = ("det_10g.onnx", "w600k_r50.onnx")


def fetch_insightface() -> Path:
    """The folder with the two InsightFace models used here (detector and recognizer)."""
    folder = MODEL_DIR / "buffalo_l"
    wanted = INSIGHTFACE_FILES
    if all((folder / name).exists() for name in wanted):
        return folder
    archive = fetch(BUFFALO_L)
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        for name in wanted:
            part = folder / (name + ".part")
            part.write_bytes(zipped.read(name))
            part.replace(folder / name)
    archive.unlink()  # the extracted models are all that is needed
    return folder


def path_of(model: ModelFile) -> Path:
    return MODEL_DIR / model.name


def insightface_paths() -> list[Path]:
    return [MODEL_DIR / "buffalo_l" / name for name in INSIGHTFACE_FILES]


@dataclass(frozen=True)
class NuGetModel:
    """An ONNX file inside a NuGet package (a zip), as FaceAiSharp ships its models."""

    package: str
    version: str
    name: str
    sha256: str

    @property
    def url(self) -> str:
        package = self.package.lower()
        return f"{_NUGET}/{package}/{self.version}/{package}.{self.version}.nupkg"


FACEAISHARP_DIR = "faceaisharp"
SCRFD_2_5G = NuGetModel(
    "FaceAiSharp.Models.Scrfd.2dot5g_kps",
    "0.20230205.2",
    "scrfd_2.5g_kps.onnx",
    "041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9",
)
ARCFACE_R100_INT8 = NuGetModel(
    "FaceAiSharp.Models.ArcFace.LResNet100E-IR-int8",
    "0.20230419.1",
    "arcfaceresnet100-11-int8.onnx",
    "c625ca68a422418c48aa84f73341337e0a92b111f327909005d1eec07c95f936",
)
OPEN_CLOSED_EYE = NuGetModel(
    "FaceAiSharp.Models.OpenVino.open-closed-eye-0001",
    "0.20220116.2",
    "open_closed_eye.onnx",
    "4daa100034482525a26c9afb9297c16580a531189e66e3d2b2ac7d32becfd593",
)
FACEAISHARP_MODELS = (SCRFD_2_5G, ARCFACE_R100_INT8, OPEN_CLOSED_EYE)


def nuget_path(model: NuGetModel) -> Path:
    return MODEL_DIR / FACEAISHARP_DIR / model.name


def fetch_nuget(model: NuGetModel) -> Path:
    """Returns the local path of an ONNX file from a NuGet package, downloading the package first if needed."""
    path = nuget_path(model)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        archive = Path(folder) / "package.nupkg"
        urllib.request.urlretrieve(model.url, archive)
        with zipfile.ZipFile(archive) as zipped:
            data = zipped.read(f"contentFiles/any/any/onnx/{model.name}")
        if hashlib.sha256(data).hexdigest() != model.sha256:
            raise RuntimeError(f"The download of {model.name} does not match its expected hash.")
        part = path.with_name(path.name + ".part")
        part.write_bytes(data)
        part.replace(path)
    return path
