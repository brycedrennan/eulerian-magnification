"""Real-time face boundary detection and adaptive skin masking via OpenCV YuNet."""

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_MODEL_PATH = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"
_DETECT_MAX_SIDE = 320


@dataclass(frozen=True)
class Face:
    """Detected face box and 5 facial landmarks in frame pixel coordinates."""

    box: tuple[float, float, float, float]  # x, y, w, h
    right_eye: tuple[float, float]
    left_eye: tuple[float, float]
    nose: tuple[float, float]
    right_mouth: tuple[float, float]
    left_mouth: tuple[float, float]
    score: float

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.box
        return (x + 0.5 * w, y + 0.5 * h)

    @property
    def area(self) -> float:
        return self.box[2] * self.box[3]


def _blend_pt(
    old: tuple[float, float], new: tuple[float, float], alpha: float
) -> tuple[float, float]:
    return (
        (1.0 - alpha) * old[0] + alpha * new[0],
        (1.0 - alpha) * old[1] + alpha * new[1],
    )


def _blend_face(old: Face, new: Face, alpha: float) -> Face:
    ox, oy, ow, oh = old.box
    nx, ny, nw, nh = new.box
    return Face(
        box=(
            (1.0 - alpha) * ox + alpha * nx,
            (1.0 - alpha) * oy + alpha * ny,
            (1.0 - alpha) * ow + alpha * nw,
            (1.0 - alpha) * oh + alpha * nh,
        ),
        right_eye=_blend_pt(old.right_eye, new.right_eye, alpha),
        left_eye=_blend_pt(old.left_eye, new.left_eye, alpha),
        nose=_blend_pt(old.nose, new.nose, alpha),
        right_mouth=_blend_pt(old.right_mouth, new.right_mouth, alpha),
        left_mouth=_blend_pt(old.left_mouth, new.left_mouth, alpha),
        score=new.score,
    )


def _sample_skin_model(
    ycrcb: np.ndarray, face: Face, ox: int, oy: int
) -> tuple[float, float, float, float] | None:
    """Estimate (cr_med, cb_med, cr_scale, cb_scale) from forehead and cheek anchor patches."""
    h, w = ycrcb.shape[:2]
    re_x, re_y = face.right_eye[0] - ox, face.right_eye[1] - oy
    le_x, le_y = face.left_eye[0] - ox, face.left_eye[1] - oy
    rm_x, rm_y = face.right_mouth[0] - ox, face.right_mouth[1] - oy
    lm_x, lm_y = face.left_mouth[0] - ox, face.left_mouth[1] - oy

    iod = max(8.0, math.hypot(le_x - re_x, le_y - re_y))
    # Upward unit vector perpendicular to the eye line.
    ux = (le_y - re_y) / iod
    uy = -(le_x - re_x) / iod
    mid_eye_x = 0.5 * (re_x + le_x)
    mid_eye_y = 0.5 * (re_y + le_y)

    # Three high-confidence skin patches: forehead, right cheek, left cheek.
    anchors = [
        (mid_eye_x + 0.42 * iod * ux, mid_eye_y + 0.42 * iod * uy, 0.20 * iod),
        (0.55 * re_x + 0.45 * rm_x, 0.55 * re_y + 0.45 * rm_y, 0.18 * iod),
        (0.55 * le_x + 0.45 * lm_x, 0.55 * le_y + 0.45 * lm_y, 0.18 * iod),
    ]
    samples = []
    for cx, cy, rad in anchors:
        r = max(2, round(rad))
        x1, x2 = max(0, round(cx) - r), min(w, round(cx) + r + 1)
        y1, y2 = max(0, round(cy) - r), min(h, round(cy) + r + 1)
        if x2 > x1 and y2 > y1:
            patch = ycrcb[y1:y2, x1:x2].reshape(-1, 3)
            # Ignore blown-out glare and near-black shadows/hair.
            valid = patch[(patch[:, 0] > 25) & (patch[:, 0] < 245)]
            if len(valid):
                samples.append(valid)
    if not samples:
        return None
    pts = np.concatenate(samples, axis=0).astype(np.float32)
    if len(pts) < 12:
        return None
    cr_med = float(np.median(pts[:, 1]))
    cb_med = float(np.median(pts[:, 2]))
    cr_mad = float(np.median(np.abs(pts[:, 1] - cr_med))) * 1.4826
    cb_mad = float(np.median(np.abs(pts[:, 2] - cb_med))) * 1.4826
    cr_scale = max(7.5, min(18.0, cr_mad * 2.4))
    cb_scale = max(7.5, min(18.0, cb_mad * 2.4))
    return cr_med, cb_med, cr_scale, cb_scale


def build_face_mask(
    frame: np.ndarray,
    faces: list[Face],
    *,
    skin: bool = True,
) -> np.ndarray:
    """Build a feathered [0, 1] float32 mask for detected face boundaries (and optional skin).

    When `skin=True`, punches out eyes and mouth and gates pixels to an adaptive YCrCb
    skin model calibrated directly from each face's forehead and cheeks.
    """
    height, width = frame.shape[:2]
    full_mask = np.zeros((height, width), dtype=np.float32)
    if not faces:
        return full_mask

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for face in faces:
        fx, fy, fw, fh = face.box
        if fw < 12 or fh < 12:
            continue
        pad = max(8, round(0.15 * max(fw, fh)))
        x1 = max(0, math.floor(fx) - pad)
        y1 = max(0, math.floor(fy) - pad)
        x2 = min(width, math.ceil(fx + fw) + pad)
        y2 = min(height, math.ceil(fy + fh) + pad)
        cw, ch = x2 - x1, y2 - y1
        if cw < 8 or ch < 8:
            continue

        # 1. Rotated face-boundary oval aligned to eye line.
        re_x, re_y = face.right_eye[0] - x1, face.right_eye[1] - y1
        le_x, le_y = face.left_eye[0] - x1, face.left_eye[1] - y1
        rm_x, rm_y = face.right_mouth[0] - x1, face.right_mouth[1] - y1
        lm_x, lm_y = face.left_mouth[0] - x1, face.left_mouth[1] - y1

        angle = math.degrees(math.atan2(le_y - re_y, le_x - re_x))
        cx = round(fx + 0.5 * fw - x1)
        cy = round(fy + 0.49 * fh - y1)
        axes = (max(4, round(0.47 * fw)), max(4, round(0.51 * fh)))

        oval = np.zeros((ch, cw), dtype=np.float32)
        cv2.ellipse(oval, (cx, cy), axes, angle, 0, 360, (1.0,), -1)

        local = oval
        if skin:
            # 2. Exclude blinking eyes and moving mouth.
            iod = max(8.0, math.hypot(le_x - re_x, le_y - re_y))
            eye_axes = (max(3, round(0.24 * iod)), max(2, round(0.15 * iod)))
            cv2.ellipse(
                local, (round(re_x), round(re_y)), eye_axes, angle, 0, 360, (0.0,), -1
            )
            cv2.ellipse(
                local, (round(le_x), round(le_y)), eye_axes, angle, 0, 360, (0.0,), -1
            )
            mouth_w = max(8.0, math.hypot(lm_x - rm_x, lm_y - rm_y))
            mouth_center = (round(0.5 * (rm_x + lm_x)), round(0.5 * (rm_y + lm_y)))
            mouth_axes = (max(4, round(0.62 * mouth_w)), max(3, round(0.16 * iod)))
            cv2.ellipse(local, mouth_center, mouth_axes, angle, 0, 360, (0.0,), -1)

            # 3. Adaptive per-face YCrCb skin probability.
            crop_ycrcb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2YCrCb)
            model = _sample_skin_model(crop_ycrcb, face, x1, y1)
            if model is not None:
                cr0, cb0, s_cr, s_cb = model
                y_ch = crop_ycrcb[..., 0].astype(np.float32)
                cr = crop_ycrcb[..., 1].astype(np.float32)
                cb = crop_ycrcb[..., 2].astype(np.float32)
                d2 = ((cr - cr0) / s_cr) ** 2 + ((cb - cb0) / s_cb) ** 2
                skin_prob = np.exp(-0.5 * np.maximum(0.0, d2 - 0.6) ** 2)
                # Suppress extreme shadows (hair/glasses) and specular highlights.
                luma_ok = np.clip((y_ch - 18.0) / 20.0, 0.0, 1.0) * np.clip(
                    (250.0 - y_ch) / 15.0, 0.0, 1.0
                )
                skin_prob = (skin_prob * luma_ok).astype(np.float32)
                # Morphological cleanup to fill tiny pores and remove isolated specks.
                skin_bin = (skin_prob > 0.35).astype(np.uint8)
                skin_bin = cv2.morphologyEx(skin_bin, cv2.MORPH_CLOSE, kernel)
                skin_bin = cv2.morphologyEx(skin_bin, cv2.MORPH_OPEN, kernel)
                local = local * np.minimum(skin_prob, skin_bin.astype(np.float32))

        sigma = min(4.5, max(2.0, 0.02 * min(fw, fh)))
        local = cv2.GaussianBlur(local, (0, 0), sigma)
        np.maximum(full_mask[y1:y2, x1:x2], local, out=full_mask[y1:y2, x1:x2])

    return np.clip(full_mask, 0.0, 1.0)


def draw_face_overlay(
    frame: np.ndarray,
    mask: np.ndarray,
    *,
    color: tuple[int, int, int] = (248, 189, 56),
) -> np.ndarray:
    """Draw anti-aliased contours around the active face/skin mask boundary."""
    out = frame.copy()
    binary = (mask >= 0.4).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(out, contours, -1, color, 2, lineType=cv2.LINE_AA)
    # Also draw inner cutout contours (eyes/mouth) subtly when present.
    all_contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is not None:
        holes = [
            c for c, h in zip(all_contours, hierarchy[0], strict=True) if h[3] != -1
        ]
        if holes:
            cv2.drawContours(out, holes, -1, color, 1, lineType=cv2.LINE_AA)
    return out


class FaceTracker:
    """Stateful real-time face detector and adaptive skin masker.

    Uses OpenCV's bundled YuNet ONNX detector (zero extra dependencies) with temporal
    EMA smoothing so face boundaries stay steady across frames.
    """

    def __init__(
        self,
        *,
        score_threshold: float = 0.6,
        detect_every: int = 2,
        smooth: float = 0.4,
        hold_frames: int = 10,
    ) -> None:
        if not 0 < score_threshold < 1:
            raise ValueError(
                f"score_threshold must be between 0 and 1, got {score_threshold}"
            )
        if detect_every < 1:
            raise ValueError(f"detect_every must be at least 1, got {detect_every}")
        if not 0 < smooth <= 1:
            raise ValueError(f"smooth must be in (0, 1], got {smooth}")
        self._score_threshold = score_threshold
        self._detect_every = detect_every
        self._smooth = smooth
        self._hold_frames = hold_frames
        self._detector: cv2.FaceDetectorYN | None = None
        self._input_size: tuple[int, int] = (0, 0)
        self._faces: list[Face] = []
        self._missed = 0
        self._frame_count = 0

    def _get_detector(self, size: tuple[int, int]) -> cv2.FaceDetectorYN:
        if self._detector is None:
            if not _MODEL_PATH.is_file():
                raise FileNotFoundError(f"face model not found: {_MODEL_PATH}")
            self._detector = cv2.FaceDetectorYN.create(
                str(_MODEL_PATH),
                "",
                size,
                self._score_threshold,
                0.3,
                5,
            )
            self._input_size = size
        elif self._input_size != size:
            self._detector.setInputSize(size)
            self._input_size = size
        return self._detector

    def detect(self, frame: np.ndarray) -> list[Face]:
        """Run YuNet on a single uint8 BGR frame and return detected faces (largest first)."""
        h, w = frame.shape[:2]
        scale = min(1.0, _DETECT_MAX_SIDE / max(w, h))
        dw = max(1, round(w * scale))
        dh = max(1, round(h * scale))
        small = (
            cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else frame
        )
        detector = self._get_detector((dw, dh))
        _, raw = detector.detect(small)
        if raw is None or len(raw) == 0:
            return []
        inv = 1.0 / scale
        faces = [
            Face(
                box=(
                    float(row[0] * inv),
                    float(row[1] * inv),
                    float(row[2] * inv),
                    float(row[3] * inv),
                ),
                right_eye=(float(row[4] * inv), float(row[5] * inv)),
                left_eye=(float(row[6] * inv), float(row[7] * inv)),
                nose=(float(row[8] * inv), float(row[9] * inv)),
                right_mouth=(float(row[10] * inv), float(row[11] * inv)),
                left_mouth=(float(row[12] * inv), float(row[13] * inv)),
                score=float(row[14]),
            )
            for row in raw
        ]
        faces.sort(key=lambda f: f.area, reverse=True)
        return faces

    def update(
        self, frame: np.ndarray, *, skin: bool = True
    ) -> tuple[np.ndarray, list[Face]]:
        """Update tracked faces for `frame` and return `(mask, faces)`."""
        if self._frame_count % self._detect_every == 0 or not self._faces:
            detected = self.detect(frame)
            if detected:
                self._missed = 0
                if self._faces:
                    smoothed: list[Face] = []
                    used: set[int] = set()
                    for new in detected:
                        nx, ny = new.center
                        best_idx = -1
                        best_dist = float("inf")
                        for idx, old in enumerate(self._faces):
                            if idx in used:
                                continue
                            ox, oy = old.center
                            d = math.hypot(nx - ox, ny - oy)
                            if d < best_dist and d < 0.6 * max(old.box[2], old.box[3]):
                                best_dist = d
                                best_idx = idx
                        if best_idx != -1:
                            used.add(best_idx)
                            smoothed.append(
                                _blend_face(self._faces[best_idx], new, self._smooth)
                            )
                        else:
                            smoothed.append(new)
                    self._faces = smoothed
                else:
                    self._faces = detected
            else:
                self._missed += 1
                if self._missed > self._hold_frames:
                    self._faces = []
        self._frame_count += 1
        return build_face_mask(frame, self._faces, skin=skin), list(self._faces)

    def reset(self) -> None:
        self._faces = []
        self._missed = 0
        self._frame_count = 0


def face_mask(frame: np.ndarray, *, skin: bool = True) -> np.ndarray:
    """Return a feathered [0, 1] float32 mask of detected faces (and skin if `skin=True`)."""
    mask, _ = FaceTracker(detect_every=1, smooth=1.0).update(frame, skin=skin)
    return mask
