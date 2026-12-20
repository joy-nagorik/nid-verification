"""FaceAiSharp in Python: SCRFD 2.5G detection, ArcFace ResNet100 (int8) embeddings and the OpenVINO
open-closed-eye model, run with ONNX Runtime on FaceAiSharp's own model files.

Ported from FaceAiSharp 0.6.38 (https://github.com/georg-jung/FaceAiSharp, MIT licence, commit 02b210ff) and from
the FaceAiSharp service of this repository (FaceService, FaceMatchService, ActiveLiveness). Pre- and
post-processing follow FaceAiSharp: SCRFD gets RGB / 255 - 0.5 at a size rounded up to a multiple of 32 (at most
640 x 640, padded at the bottom and right), keeps scores of 0.5 or more and merges boxes overlapping more than
0.4. ArcFace gets the face moved onto the 112 x 112 InsightFace template by a least-squares affine transform,
as raw RGB values. The eye model gets a 32 x 32 BGR crop as value / 255 - 0.5.
"""

import importlib.metadata
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import model_files
from .active import BLINK, STRAIGHT, TURN_LEFT, StepOutcome
from .images import Analysis, Face, bicubic, largest_first, resize
from .rotation import FIVE_POINTS, find_upright_rotation, rotate

FACEAISHARP_VERSION = "0.6.38"

# ScrfdDetectorOptions defaults.
MIN_CONFIDENCE = 0.5
NMS_THRESHOLD = 0.4
MAX_INPUT = 640
# The 2.5G KPS model has 9 outputs: scores, boxes and keypoints for three strides, two anchors each.
STRIDES = (8, 16, 32)
ANCHORS = 2

# InsightFace's five-point template for 112 x 112 ArcFace input (FaceAiSharp's
# ExpectedLandmarkPositionsInsightface): left eye, right eye, nose, left and right mouth corners.
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float64,
)
ARCFACE_SIZE = 112
EYE_SIZE = 32


def _round(value: float) -> int:
    """Math.Round / MathF.Round in .NET: to the nearest integer, halves to even. Python's round does the same."""
    return int(round(value))


def away_from_zero(value: float) -> int:
    """.NET's "0" number format rounds halves away from zero."""
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


# --- SCRFD -----------------------------------------------------------------------------------------------


def scrfd_input(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """The input tensor for an RGB picture, and the factor from input to picture coordinates.

    ScrfdDetector.DetectFaces: the size rounded up to a multiple of 32, or 640 x 640 if that is larger in either
    direction; ImageSharp's BoxPad resize anchored top left on black (pads without scaling when the picture is
    smaller in both directions, otherwise scales it to fit, then pads).
    """
    height, width = rgb.shape[:2]
    target_w, target_h = math.ceil(width / 32) * 32, math.ceil(height / 32) * 32
    if target_w > MAX_INPUT or target_h > MAX_INPUT:
        target_w = target_h = MAX_INPUT
    fit = float(np.float32(min(target_w / width, target_h / height, 1.0)))
    scale = float(np.float32(1) / np.float32(fit))

    if (width, height) == (target_w, target_h):
        placed = rgb
    else:
        if width < target_w and height < target_h:
            new_w, new_h = width, height
        else:
            # ResizeMode.Pad: the tighter direction fills the target, the other is rounded.
            percent_w = np.float32(target_w) / np.float32(width)
            percent_h = np.float32(target_h) / np.float32(height)
            if percent_h < percent_w:
                new_w, new_h = _round(float(np.float32(width) * percent_h)), target_h
            else:
                new_w, new_h = target_w, _round(float(np.float32(height) * percent_w))
        placed = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        placed[:new_h, :new_w] = resize(rgb, new_w, new_h)

    tensor = placed.astype(np.float32) * np.float32(1 / 255.0) - np.float32(0.5)
    return tensor.transpose(2, 0, 1)[np.newaxis].copy(), scale


def non_max_suppression(boxes: np.ndarray, threshold: float) -> list[int]:
    """Indices to keep of boxes (left, top, right, bottom) ordered by confidence, as ScrfdDetector does it
    (areas with +1, a box goes when it overlaps a kept one by more than the threshold)."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    discarded = np.zeros(len(boxes), dtype=bool)
    keep: list[int] = []
    for i in range(len(boxes)):
        if discarded[i]:
            continue
        keep.append(i)
        w = np.maximum(np.minimum(x2, x2[i]) - np.maximum(x1, x1[i]) + 1, 0)
        h = np.maximum(np.minimum(y2, y2[i]) - np.maximum(y1, y1[i]) + 1, 0)
        inter = w * h
        discarded |= inter / (areas[i] + areas - inter) > threshold
    return keep


def scrfd_faces(outputs: Sequence[np.ndarray], input_w: int, scale: float) -> list[Face]:
    """Faces from the nine SCRFD outputs, ordered by confidence after non-maximum suppression."""
    scale32 = np.float32(scale)
    found: list[tuple[np.ndarray, np.ndarray, float]] = []
    for index, stride in enumerate(STRIDES):
        scores = outputs[index].reshape(-1)
        hits = np.nonzero(scores >= MIN_CONFIDENCE)[0]
        if hits.size == 0:
            continue
        distances = outputs[index + len(STRIDES)].reshape(-1, 4)[hits] * scale32 * np.float32(stride)
        points = outputs[index + 2 * len(STRIDES)].reshape(-1, 10)[hits] * scale32 * np.float32(stride)
        per_row = (input_w // stride) * ANCHORS
        x = ((hits % per_row) // ANCHORS * stride).astype(np.float32) * scale32
        y = (hits // per_row * stride).astype(np.float32) * scale32
        boxes = np.stack(
            [x - distances[:, 0], y - distances[:, 1], distances[:, 0] + distances[:, 2], distances[:, 1] + distances[:, 3]],
            axis=1,
        )
        landmarks = np.stack([points[:, 0::2] + x[:, None], points[:, 1::2] + y[:, None]], axis=2)
        found.extend(zip(boxes, landmarks, scores[hits].tolist(), strict=True))
    if not found:
        return []

    found.sort(key=lambda item: -item[2])
    corners = np.array([[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b, _, _ in found], dtype=np.float32)
    return [
        Face(
            float(found[i][0][0]),
            float(found[i][0][1]),
            float(found[i][0][2]),
            float(found[i][0][3]),
            float(found[i][2]),
            tuple((float(px), float(py)) for px, py in found[i][1]),
        )
        for i in non_max_suppression(corners, NMS_THRESHOLD)
    ]


# --- ArcFace ---------------------------------------------------------------------------------------------


def alignment_matrix(landmarks: Sequence[tuple[float, float]]) -> np.ndarray:
    """The 2 x 3 affine matrix that best moves the five landmarks onto the template (least squares, six free
    parameters, as FaceAiSharp's EstimateAffinityMatrix)."""
    a = np.zeros((10, 6))
    b = np.zeros(10)
    for i, ((x, y), (u, v)) in enumerate(zip(landmarks, ARCFACE_TEMPLATE, strict=True)):
        a[2 * i] = (x, y, 1, 0, 0, 0)
        a[2 * i + 1] = (0, 0, 0, x, y, 1)
        b[2 * i], b[2 * i + 1] = u, v
    solution = np.linalg.lstsq(a, b, rcond=None)[0]
    return solution.reshape(2, 3)


def align_face(rgb: np.ndarray, landmarks: Sequence[tuple[float, float]]) -> np.ndarray:
    """The 112 x 112 RGB face for ArcFace (ArcFaceEmbeddingsGenerator.AlignFaceUsingLandmarks).

    As in FaceAiSharp: crop the area the output can come from, scale it with a proper resize by the matrix's
    scale factors, then apply the remaining rotation and shift with an affine transform.
    """
    m = alignment_matrix(landmarks)
    inverse = np.linalg.inv(np.vstack([m, [0, 0, 1]]))
    corners = inverse @ np.array([[0, ARCFACE_SIZE, 0, ARCFACE_SIZE], [0, 0, ARCFACE_SIZE, ARCFACE_SIZE], [1, 1, 1, 1]])
    left, top = corners[0].min(), corners[1].min()
    area = (int(left), int(top), int(corners[0].max() - left), int(corners[1].max() - top))

    height, width = rgb.shape[:2]
    x0, y0 = max(area[0], 0), max(area[1], 0)
    x1, y1 = min(area[0] + area[2], width), min(area[1] + area[3], height)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("The face is outside the picture.")
    crop = rgb[y0:y1, x0:x1]

    h_scale, v_scale = math.hypot(m[0, 0], m[0, 1]), math.hypot(m[1, 0], m[1, 1])
    scaled = resize(crop, _round(crop.shape[1] * h_scale), _round(crop.shape[0] * v_scale))

    # From the scaled crop to the output: undo the crop and the scaling, then apply the matrix.
    linear = m[:, :2] @ np.diag([1 / h_scale, 1 / v_scale])
    shift = np.array([max(0.0, area[0] * h_scale), max(0.0, area[1] * v_scale)])
    forward = np.vstack([np.column_stack([linear, linear @ shift + m[:, 2]]), [0, 0, 1]])
    aligned = affine_transform(scaled, forward, ARCFACE_SIZE)

    # ImageSharp's canvas ends where the transformed picture ends; a smaller result is padded back to size.
    source_h, source_w = scaled.shape[:2]
    ends = forward[:2] @ np.array([[0, source_w, 0, source_w], [0, 0, source_h, source_h], [1, 1, 1, 1]])
    canvas_w = min(ARCFACE_SIZE, math.ceil(ends[0].max()))
    canvas_h = min(ARCFACE_SIZE, math.ceil(ends[1].max()))
    if canvas_w < ARCFACE_SIZE or canvas_h < ARCFACE_SIZE:
        aligned = pad_resize(aligned[: max(canvas_h, 1), : max(canvas_w, 1)], ARCFACE_SIZE)
    return aligned


def affine_transform(source: np.ndarray, forward: np.ndarray, size: int) -> np.ndarray:
    """ImageSharp's affine Transform with the bicubic resampler, for a transform that does not scale: each output
    pixel (x, y) samples the source at inverse(x, y) from the 4 x 4 pixels around it that lie inside the source,
    with the weights renormalised; with no such pixel it is black."""
    inverse = np.linalg.inv(forward)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    sx = inverse[0, 0] * xs + inverse[0, 1] * ys + inverse[0, 2]
    sy = inverse[1, 0] * xs + inverse[1, 1] * ys + inverse[1, 2]
    height, width = source.shape[:2]
    left, top = np.floor(sx).astype(int), np.floor(sy).astype(int)
    total = np.zeros((size, size, source.shape[2]))
    weights = np.zeros((size, size))
    for j in range(-1, 3):
        for i in range(-1, 3):
            px, py = left + i, top + j
            weight = bicubic(sx - px) * bicubic(sy - py)
            weight *= (px >= 0) & (px < width) & (py >= 0) & (py < height)
            total += weight[..., None] * source[np.clip(py, 0, height - 1), np.clip(px, 0, width - 1)]
            weights += weight
    total /= np.where(weights == 0, 1, weights)[..., None]
    return np.round(np.clip(total, 0, 255)).astype(np.uint8)


def pad_resize(rgb: np.ndarray, size: int) -> np.ndarray:
    """ImageSharp's ResizeMode.Pad to a square: scaled to fit (the tighter side fills it), centred on black."""
    height, width = rgb.shape[:2]
    if (width, height) == (size, size):
        return rgb
    percent_w, percent_h = np.float32(size) / np.float32(width), np.float32(size) / np.float32(height)
    if percent_h < percent_w:
        new_w, new_h = _round(float(np.float32(width) * percent_h)), size
    else:
        new_w, new_h = size, _round(float(np.float32(height) * percent_w))
    placed = np.zeros((size, size, 3), dtype=np.uint8)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    placed[top : top + new_h, left : left + new_w] = resize(rgb, new_w, new_h)
    return placed


def arcface_input(aligned_rgb: np.ndarray) -> np.ndarray:
    """ArcFace takes the RGB values as they are, as floats."""
    return aligned_rgb.astype(np.float32).transpose(2, 0, 1)[np.newaxis].copy()


# --- Eye state -------------------------------------------------------------------------------------------


def eye_input(crop_rgb: np.ndarray) -> np.ndarray:
    """OpenVinoOpenClosedEye0001: ResizeMode.Pad to 32 x 32 (centred, black), BGR, value / 255 - 0.5."""
    placed = pad_resize(crop_rgb, EYE_SIZE)
    bgr = placed[:, :, ::-1].astype(np.float32) * np.float32(1 / 255.0) - np.float32(0.5)
    return bgr.transpose(2, 0, 1)[np.newaxis].copy()


# --- Active liveness rules (ActiveLivenessRules in ActiveLiveness.cs) -------------------------------------

MIN_FRAMES = 5
MIN_FACE_SHARE = 0.8
MAX_CROWD_SHARE = 0.2
STRAIGHT_YAW = 12.0
TURN_YAW = 20.0
# The eye state model needs eyes at least this many pixels across.
MIN_EYE_BOX = 16


@dataclass(frozen=True)
class FrameSignals:
    """What one camera frame shows."""

    faces: int
    yaw: float = 0.0
    """Head turn in degrees, positive when the person turns to their own left."""
    eyes_closed: bool | None = None
    """Both eyes closed (a wink does not count); None if the eyes were too small to tell."""


def _blinked(closed: Sequence[bool | None]) -> bool:
    """Eyes open, then closed, then open again, in that order. Frames that could not tell are skipped."""
    stage = 0
    for value in (c for c in closed if c is not None):
        if (stage in (0, 2)) == (not value):
            stage += 1
        if stage == 3:
            return True
    return False


def judge(step: str, frames: Sequence[FrameSignals]) -> StepOutcome:
    seen = [(i, f) for i, f in enumerate(frames) if f.faces > 0]
    best: int | None = None
    if seen:
        key = {
            STRAIGHT: lambda item: -abs(item[1].yaw),
            BLINK: lambda item: 1 if item[1].eyes_closed is True else 0,
            TURN_LEFT: lambda item: item[1].yaw,
        }.get(step, lambda item: -item[1].yaw)
        best = max(seen, key=key)[0]

    def outcome(passed: bool, detail: str) -> StepOutcome:
        return StepOutcome(step, passed, detail, len(frames), len(seen), best)

    if len(frames) < MIN_FRAMES:
        return outcome(False, f"Only {len(frames)} frames were captured; at least {MIN_FRAMES} are needed.")
    if len(seen) < len(frames) * MIN_FACE_SHARE:
        return outcome(False, f"A face was visible in only {len(seen)} of {len(frames)} frames.")
    if sum(f.faces > 1 for f in frames) > len(frames) * MAX_CROWD_SHARE:
        return outcome(False, "More than one face was visible.")

    yaws = [f.yaw for _, f in seen]
    if step == STRAIGHT:
        facing = sum(abs(y) <= STRAIGHT_YAW for y in yaws)
        return outcome(facing >= 3, f"Facing the camera in {facing} frames.")
    if step == BLINK:
        blinked = _blinked([f.eyes_closed for _, f in seen])
        return outcome(blinked, "A blink was seen." if blinked else "No full blink was seen.")
    sign = 1 if step == TURN_LEFT else -1
    turned = max(0.0, max(y * sign for y in yaws))
    count = sum(y * sign >= TURN_YAW for y in yaws)
    side = "left" if step == TURN_LEFT else "right"
    return outcome(
        count >= 2,
        f"Turned about {away_from_zero(turned)}° to the {side} "
        f"(needs {away_from_zero(TURN_YAW)}° in at least 2 frames).",
    )


def yaw_degrees(landmarks: Sequence[tuple[float, float]]) -> float:
    """The head turn from where the nose sits between the eyes. With the nose about 0.9 half eye distances in
    front of the eyes, the offset ratio is 0.9 x tan(yaw). Approximate, but enough for a turn. Landmarks are
    from an unmirrored camera picture."""
    left, right = (landmarks[0], landmarks[1]) if landmarks[0][0] <= landmarks[1][0] else (landmarks[1], landmarks[0])
    nose = landmarks[2]
    to_left, to_right = nose[0] - left[0], right[0] - nose[0]
    if to_left + to_right <= 0:
        return 0.0
    ratio = min(max((to_left - to_right) / (to_left + to_right), -0.99), 0.99)
    # Turning to their own left moves the nose towards the right of an unmirrored picture.
    return math.degrees(math.atan(ratio / 0.9))


# --- Engine ----------------------------------------------------------------------------------------------


def _session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class FaceAiSharpEngine:
    """Detection, comparison and active liveness with FaceAiSharp's models (FaceService and friends)."""

    id = "faceaisharp"
    name = "FaceAiSharp"
    capabilities = ("detect", "match", "active")
    model = "SCRFD 2.5G, ArcFace ResNet100 (int8), OpenVINO open-closed-eye-0001"
    upright_points = FIVE_POINTS
    thumbnail_margin = 0.25
    thumbnail_quality = 85
    judge = staticmethod(judge)

    def __init__(self) -> None:
        self.version = FACEAISHARP_VERSION
        self.runtime = f"ONNX Runtime {importlib.metadata.version('onnxruntime')}"
        self.match_threshold = float(os.getenv("FACEAISHARP_MATCH_THRESHOLD", "0.42"))
        self.no_match_threshold = float(os.getenv("FACEAISHARP_NO_MATCH_THRESHOLD", "0.28"))
        self._detector = None
        self._embedder = None
        self._eyes = None

    def load(self) -> None:
        # The detector serves every task; the other two models load when first needed.
        self._detector = _session(model_files.fetch_nuget(model_files.SCRFD_2_5G))

    # FaceService.Detect
    def detect(self, picture: np.ndarray) -> list[Face]:
        """All faces with five landmarks and confidence of 0.5 or more, largest first."""
        rgb = np.ascontiguousarray(picture[:, :, ::-1])
        tensor, scale = scrfd_input(rgb)
        outputs = self._detector.run(None, {self._detector.get_inputs()[0].name: tensor})
        faces = scrfd_faces(outputs, tensor.shape[3], scale)
        return largest_first([f for f in faces if len(f.landmarks) >= 5 and f.confidence >= MIN_CONFIDENCE])

    def find_upright_rotation(self, picture: np.ndarray) -> int:
        return find_upright_rotation(picture, self.detect, self.upright_points)

    @staticmethod
    def _fills_frame(face: Face, picture: np.ndarray) -> bool:
        height, width = picture.shape[:2]
        return face.width > width * 0.5 or face.height > height * 0.5

    @staticmethod
    def _padded(picture: np.ndarray) -> tuple[np.ndarray, int, int]:
        height, width = picture.shape[:2]
        pad_x, pad_y = width // 2, height // 2
        padded = np.full((height + 2 * pad_y, width + 2 * pad_x, 3), 127, dtype=np.uint8)
        padded[pad_y : pad_y + height, pad_x : pad_x + width] = picture
        return padded, pad_x, pad_y

    def close_up(self, picture: np.ndarray) -> Face | None:
        """The largest face found once a grey border is added (what FaceService.Analyze falls back to), in the
        coordinates of the picture itself."""
        padded, pad_x, pad_y = self._padded(picture)
        faces = self.detect(padded)
        return faces[0].shifted(-pad_x, -pad_y) if faces else None

    def analyze_upright(self, picture: np.ndarray) -> Analysis | None:
        """FaceService.Analyze: the largest face and its embedding. None when there is no face."""
        faces = self.detect(picture)
        if faces and not self._fills_frame(faces[0], picture):
            return Analysis(picture, faces[0], self.embed(picture, faces[0]), len(faces))

        # A face that fills the frame (close-up selfie, cropped photo) is missed or gets badly placed
        # landmarks, which ruins the similarity score. Retry with a border around the picture.
        padded, pad_x, pad_y = self._padded(picture)
        padded_faces = self.detect(padded)
        if not padded_faces:
            return Analysis(picture, faces[0], self.embed(picture, faces[0]), len(faces)) if faces else None
        embedding = self.embed(padded, padded_faces[0])
        return Analysis(picture, padded_faces[0].shifted(-pad_x, -pad_y), embedding, len(padded_faces))

    def analyze(self, picture: np.ndarray) -> Analysis | None:
        """FaceMatchService.Analyze: turns the picture so the face is upright, then analyses it."""
        return self.analyze_upright(rotate(picture, self.find_upright_rotation(picture)))

    def embed(self, picture: np.ndarray, face: Face) -> np.ndarray:
        if self._embedder is None:
            self._embedder = _session(model_files.fetch_nuget(model_files.ARCFACE_R100_INT8))
        aligned = align_face(np.ascontiguousarray(picture[:, :, ::-1]), face.landmarks)
        output = self._embedder.run(None, {self._embedder.get_inputs()[0].name: arcface_input(aligned)})[0]
        embedding = output.reshape(-1).astype(np.float32)
        return embedding / np.float32(math.sqrt(float(np.sum(embedding.astype(np.float64) ** 2))))

    def eye_is_open(self, crop: np.ndarray) -> bool:
        if self._eyes is None:
            self._eyes = _session(model_files.fetch_nuget(model_files.OPEN_CLOSED_EYE))
        rgb = np.ascontiguousarray(crop[:, :, ::-1])
        scores = self._eyes.run(None, {self._eyes.get_inputs()[0].name: eye_input(rgb)})[0].reshape(-1)
        return bool(scores[0] < scores[1])

    # ActiveLivenessService.Read
    def read(self, frame: np.ndarray) -> FrameSignals:
        found = self.detect(frame)
        if not found:
            return FrameSignals(0)
        face = found[0]
        return FrameSignals(len(found), yaw_degrees(face.landmarks), self._eyes_closed(frame, face))

    def _eyes_closed(self, frame: np.ndarray, face: Face) -> bool | None:
        (ax, ay), (bx, by) = face.landmarks[0], face.landmarks[1]
        # A square around each eye, two thirds of the distance between them.
        side = math.hypot(ax - bx, ay - by) * 2 / 3
        if side < MIN_EYE_BOX:
            return None
        height, width = frame.shape[:2]
        open_eyes = 0
        for x, y in ((ax, ay), (bx, by)):
            left, top = _round(x - side / 2), _round(y - side / 2)
            size = _round(side)
            x0, y0 = max(left, 0), max(top, 0)
            x1, y1 = min(left + size, width), min(top + size, height)
            if x1 - x0 < MIN_EYE_BOX or y1 - y0 < MIN_EYE_BOX:
                return None
            if self.eye_is_open(frame[y0:y1, x0:x1]):
                open_eyes += 1
        return open_eyes == 0
