"""Real-time face boundary detection and adaptive skin masking via OpenCV YuNet."""

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_MODEL_PATH = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"
_DETECT_MAX_SIDE = 320

_SkinModel = tuple[float, float, float, float]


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


def _adaptive_alpha(base: float, disp_frac: float) -> float:
    """Damp tiny detector/pixel jitter when still while tracking real motion fast."""
    if base >= 1.0:
        return 1.0
    t = min(1.0, max(0.0, (disp_frac - 0.005) / 0.035))
    return base * (0.15 + 0.85 * t)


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


def _blend_skin_model(old: _SkinModel, new: _SkinModel, alpha: float) -> _SkinModel:
    return (
        (1.0 - alpha) * old[0] + alpha * new[0],
        (1.0 - alpha) * old[1] + alpha * new[1],
        (1.0 - alpha) * old[2] + alpha * new[2],
        (1.0 - alpha) * old[3] + alpha * new[3],
    )


def _clean_skin_components(binary: np.ndarray, min_area: int) -> np.ndarray:
    """Drop tiny detached skin islands while keeping primary facial skin regions."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if num_labels <= 1:
        return binary
    areas = stats[1:, cv2.CC_STAT_AREA]
    threshold = max(min_area, int(0.08 * int(areas.max())))
    keep = np.zeros(num_labels, dtype=np.uint8)
    keep[1:] = (areas >= threshold).astype(np.uint8)
    return keep[labels.astype(np.intp, copy=False)]


def _smooth_contour(contour: np.ndarray, passes: int = 2) -> np.ndarray:
    """Periodically smooth a closed pixel contour to remove staircase jitter."""
    pts = contour[:, 0, :].astype(np.float32)
    n = len(pts)
    if n < 12:
        return contour
    half = min(6, max(2, n // 24))
    kernel = np.ones(2 * half + 1, dtype=np.float32) / (2 * half + 1)
    for _ in range(passes):
        padded = np.pad(pts, ((half, half), (0, 0)), mode="wrap")
        pts = np.column_stack(
            [
                np.convolve(padded[:, 0], kernel, mode="valid"),
                np.convolve(padded[:, 1], kernel, mode="valid"),
            ]
        )
    return np.round(pts).astype(np.int32).reshape(-1, 1, 2)


def _sample_skin_model(
    ycrcb: np.ndarray, face: Face, ox: int, oy: int
) -> _SkinModel | None:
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


def _build_face_mask_and_models(
    frame: np.ndarray,
    faces: list[Face],
    *,
    skin: bool = True,
    prev_models: list[_SkinModel | None] | None = None,
    model_alpha: float = 1.0,
) -> tuple[np.ndarray, list[_SkinModel | None]]:
    height, width = frame.shape[:2]
    full_mask = np.zeros((height, width), dtype=np.float32)
    models: list[_SkinModel | None] = []
    if not faces:
        return full_mask, models

    for idx, face in enumerate(faces):
        prev_model = (
            prev_models[idx]
            if prev_models is not None and idx < len(prev_models)
            else None
        )
        fx, fy, fw, fh = face.box
        if fw < 12 or fh < 12:
            models.append(prev_model)
            continue
        pad = max(8, round(0.15 * max(fw, fh)))
        x1 = max(0, math.floor(fx) - pad)
        y1 = max(0, math.floor(fy) - pad)
        x2 = min(width, math.ceil(fx + fw) + pad)
        y2 = min(height, math.ceil(fy + fh) + pad)
        cw, ch = x2 - x1, y2 - y1
        if cw < 8 or ch < 8:
            models.append(prev_model)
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
        used_model = prev_model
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

            # 3. Pre-blur crop before adaptive YCrCb classification to kill camera grain.
            min_side = min(fw, fh)
            pre_sigma = min(5.5, max(1.8, 0.02 * min_side))
            crop_ycrcb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2YCrCb)
            crop_ycrcb = cv2.GaussianBlur(crop_ycrcb, (0, 0), pre_sigma)
            raw_model = _sample_skin_model(crop_ycrcb, face, x1, y1)
            if raw_model is not None:
                used_model = (
                    _blend_skin_model(prev_model, raw_model, model_alpha)
                    if prev_model is not None and model_alpha < 1.0
                    else raw_model
                )
            if used_model is not None:
                cr0, cb0, s_cr, s_cb = used_model
                y_ch = crop_ycrcb[..., 0].astype(np.float32)
                cr = crop_ycrcb[..., 1].astype(np.float32)
                cb = crop_ycrcb[..., 2].astype(np.float32)
                d2 = ((cr - cr0) / s_cr) ** 2 + ((cb - cb0) / s_cb) ** 2
                skin_prob = np.exp(-0.5 * np.maximum(0.0, d2 - 0.7) ** 2)
                # Suppress extreme shadows (hair/glasses) and specular highlights.
                luma_ok = np.clip((y_ch - 18.0) / 20.0, 0.0, 1.0) * np.clip(
                    (250.0 - y_ch) / 15.0, 0.0, 1.0
                )
                skin_prob = (skin_prob * luma_ok).astype(np.float32)
                # Continuous float32 morphology avoids hard binary threshold flicker.
                k = max(5, min(15, round(0.055 * min_side) | 1))
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                skin_soft = cv2.morphologyEx(skin_prob, cv2.MORPH_CLOSE, kernel)
                skin_soft = cv2.morphologyEx(skin_soft, cv2.MORPH_OPEN, kernel)
                # Drop detached specks outside primary skin regions without hardening the boundary.
                keep = _clean_skin_components(
                    (skin_soft > 0.2).astype(np.uint8),
                    min_area=max(24, int(0.015 * fw * fh)),
                )
                keep = cv2.dilate(keep, kernel)
                skin_sigma = min(6.0, max(2.0, 0.025 * min_side))
                skin_soft = cv2.GaussianBlur(
                    (skin_soft * keep.astype(np.float32)), (0, 0), skin_sigma
                )
                local = local * skin_soft

        models.append(used_model)
        sigma = min(5.0, max(2.0, 0.022 * min(fw, fh)))
        local = cv2.GaussianBlur(local, (0, 0), sigma)
        np.maximum(full_mask[y1:y2, x1:x2], local, out=full_mask[y1:y2, x1:x2])

    return np.clip(full_mask, 0.0, 1.0), models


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
    mask, _ = _build_face_mask_and_models(frame, faces, skin=skin)
    return mask


def draw_face_overlay(
    frame: np.ndarray,
    mask: np.ndarray,
    *,
    color: tuple[int, int, int] = (248, 189, 56),
) -> np.ndarray:
    """Draw smooth anti-aliased contours around the active face/skin mask boundary."""
    out = frame.copy()
    binary = (mask >= 0.4).astype(np.uint8)
    min_outer = max(64.0, 0.0015 * mask.size)
    min_hole = max(36.0, 0.0005 * mask.size)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = [_smooth_contour(c) for c in contours if cv2.contourArea(c) >= min_outer]
    if outer:
        cv2.drawContours(out, outer, -1, color, 2, lineType=cv2.LINE_AA)
    # Also draw inner cutout contours (eyes/mouth) subtly when present.
    all_contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    if hierarchy is not None:
        holes = [
            _smooth_contour(c)
            for c, h in zip(all_contours, hierarchy[0], strict=True)
            if h[3] != -1 and cv2.contourArea(c) >= min_hole
        ]
        if holes:
            cv2.drawContours(out, holes, -1, color, 1, lineType=cv2.LINE_AA)
    return out


class FaceTracker:
    """Stateful real-time face detector and adaptive skin masker.

    Uses OpenCV's bundled YuNet ONNX detector (zero extra dependencies) with adaptive
    temporal smoothing on landmarks, skin color models, and the rendered mask so face
    boundaries stay calm when still and track cleanly on motion.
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
        self._skin_models: list[_SkinModel | None] = []
        self._prev_mask: np.ndarray | None = None
        self._prev_center: tuple[float, float] | None = None
        self._last_skin: bool | None = None
        self._frame_shape: tuple[int, int] | None = None
        self._motion_frac: float = 0.0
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
        shape = (frame.shape[0], frame.shape[1])
        if self._frame_shape is not None and self._frame_shape != shape:
            self.reset()
        self._frame_shape = shape
        prev_faces = self._faces
        disp_frac = 0.0
        if self._frame_count % self._detect_every == 0 or not self._faces:
            detected = self.detect(frame)
            if detected:
                self._missed = 0
                if self._faces:
                    smoothed: list[Face] = []
                    aligned_models: list[_SkinModel | None] = []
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
                            old = self._faces[best_idx]
                            size = max(old.box[2], old.box[3], 1.0)
                            move = max(
                                best_dist,
                                abs(new.box[2] - old.box[2]),
                                abs(new.box[3] - old.box[3]),
                            )
                            face_disp = move / size
                            disp_frac = max(disp_frac, face_disp)
                            alpha = _adaptive_alpha(self._smooth, face_disp)
                            smoothed.append(_blend_face(old, new, alpha))
                            aligned_models.append(
                                self._skin_models[best_idx]
                                if best_idx < len(self._skin_models)
                                else None
                            )
                        else:
                            smoothed.append(new)
                            aligned_models.append(None)
                    self._faces = smoothed
                    self._skin_models = aligned_models
                else:
                    self._faces = detected
                    self._skin_models = [None] * len(detected)
            else:
                self._missed += 1
                max_missed = max(1, self._hold_frames // self._detect_every)
                if self._missed > max_missed:
                    self._faces = []
                    self._skin_models = []
                    self._prev_mask = None
                    self._prev_center = None
        self._frame_count += 1
        self._motion_frac = max(disp_frac, self._motion_frac * 0.7)

        model_alpha = 0.08 if self._smooth < 1.0 else 1.0
        raw_mask, self._skin_models = _build_face_mask_and_models(
            frame,
            self._faces,
            skin=skin,
            prev_models=self._skin_models,
            model_alpha=model_alpha,
        )

        # Motion-compensated temporal mask smoothing removes per-frame skin boundary buzz.
        if (
            self._smooth < 1.0
            and self._faces
            and self._prev_mask is not None
            and self._prev_mask.shape == raw_mask.shape
            and self._last_skin == skin
        ):
            prior = self._prev_mask
            if (
                len(self._faces) == 1
                and len(prev_faces) == 1
                and self._prev_center is not None
            ):
                dx = self._faces[0].center[0] - self._prev_center[0]
                dy = self._faces[0].center[1] - self._prev_center[1]
                if abs(dx) > 0.05 or abs(dy) > 0.05:
                    mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
                    prior = cv2.warpAffine(
                        prior,
                        mat,
                        (raw_mask.shape[1], raw_mask.shape[0]),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0.0,
                    )
            mask_alpha = (
                _adaptive_alpha(0.55, self._motion_frac)
                if len(self._faces) == 1
                else 0.35
            )
            mask = np.clip(
                (1.0 - mask_alpha) * prior + mask_alpha * raw_mask, 0.0, 1.0
            ).astype(np.float32)
        else:
            mask = raw_mask

        self._prev_mask = mask if self._faces else None
        self._prev_center = self._faces[0].center if len(self._faces) == 1 else None
        self._last_skin = skin
        return mask, list(self._faces)

    def reset(self) -> None:
        self._faces = []
        self._skin_models = []
        self._prev_mask = None
        self._prev_center = None
        self._last_skin = None
        self._frame_shape = None
        self._motion_frac = 0.0
        self._missed = 0
        self._frame_count = 0


def face_mask(frame: np.ndarray, *, skin: bool = True) -> np.ndarray:
    """Return a feathered [0, 1] float32 mask of detected faces (and skin if `skin=True`)."""
    mask, _ = FaceTracker(detect_every=1, smooth=1.0).update(frame, skin=skin)
    return mask
