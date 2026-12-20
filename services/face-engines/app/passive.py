"""Passive liveness: is the face in one picture real, or a printed photo or a screen?"""

import importlib.metadata
import threading

import cv2
import numpy as np

from . import model_files
from .images import Face

SIZE = 80
# In the published weights, class 1 is a real face; classes 0 and 2 are two kinds of spoof.
REAL_CLASS = 1


def crop_box(picture_width: int, picture_height: int, face: Face, scale: float) -> tuple[int, int, int, int]:
    """The region around a face that a model looks at: the face box enlarged by ``scale``, kept inside the
    picture. Returns left, top, right, bottom, all inclusive. Same rule as the original project."""
    scale = min((picture_height - 1) / face.height, (picture_width - 1) / face.width, scale)
    width, height = face.width * scale, face.height * scale
    center_x, center_y = face.left + face.width / 2, face.top + face.height / 2
    # Shift, rather than cut, a region that crosses an edge.
    left = min(max(center_x - width / 2, 0), picture_width - 1 - width)
    top = min(max(center_y - height / 2, 0), picture_height - 1 - height)
    return int(max(left, 0)), int(max(top, 0)), int(left + width), int(top + height)


class MiniFasNetEngine:
    """The two MiniFASNet models of Silent-Face-Anti-Spoofing, whose probabilities are averaged."""

    id = "minifasnet"
    name = "MiniFASNet"
    capabilities = ("passive",)
    model = "MiniFASNetV2 (2.7x crop) + MiniFASNetV1SE (4x crop), faces found by YuNet"

    def __init__(self) -> None:
        self.version = "Silent-Face"
        self.runtime = f"PyTorch {importlib.metadata.version('torch')}"
        self._lock = threading.Lock()
        self._models: list = []

    def load(self) -> None:
        import torch

        from .minifasnet import mini_fas_net_v1_se, mini_fas_net_v2

        models = []
        for file, build, scale in (
            (model_files.MINIFAS_V2, mini_fas_net_v2, 2.7),
            (model_files.MINIFAS_V1SE, mini_fas_net_v1_se, 4.0),
        ):
            # weights_only refuses to run any code stored in the file.
            state = torch.load(model_files.fetch(file), map_location="cpu", weights_only=True)
            network = build()
            network.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
            models.append((network.eval(), scale))
        self._models = models

    def real_probability(self, picture: np.ndarray, face: Face) -> tuple[float, bool]:
        """The averaged probability that the face is real, and whether "real" is the most likely class."""
        import torch

        height, width = picture.shape[:2]
        total = np.zeros(3)
        with self._lock, torch.inference_mode():
            for network, scale in self._models:
                left, top, right, bottom = crop_box(width, height, face, scale)
                patch = cv2.resize(picture[top : bottom + 1, left : right + 1], (SIZE, SIZE))
                # The models were trained on BGR values from 0 to 255.
                tensor = torch.from_numpy(patch.transpose(2, 0, 1).copy()).float().unsqueeze(0)
                total += torch.softmax(network(tensor), dim=1)[0].numpy()
        average = total / len(self._models)
        return float(average[REAL_CLASS]), int(average.argmax()) == REAL_CLASS
