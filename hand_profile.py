"""
hand_profile.py
Webcam hand tracking (MediaPipe) -> landmarks, 5-point hand profile, metric 3D.

Profile order (index: name -> MediaPipe landmark):
  0 middle_tip      -> 12
  1 middle_joint    -> 10 (PIP, default) or 11 (DIP)
  2 middle_knuckle  -> 9  (MCP)
  3 palm_centre     -> mean of 0, 5, 9, 13, 17
  4 palm_base       -> 0  (wrist)

`landmarks` / `profile` are MediaPipe-normalised: x, y in [0, 1] of the image,
z relative depth. `landmarks3d` / `profile3d` are approximate metric 3D
positions in the camera frame (metres; X right, Y down, Z away from the
camera): MediaPipe's metric "world" landmarks (hand shape in metres) are
placed at the distance given by the scale between them and the 2D landmarks
(weak perspective, Z = f / scale), with f from an assumed field of view.
`world` keeps the raw world landmarks (used for pose recognition).

Works with the legacy `mediapipe.solutions` API and, if that is missing in
your MediaPipe version, with the Tasks API (downloads hand_landmarker.task).
"""
from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROFILE_NAMES = ["middle_tip", "middle_joint", "middle_knuckle", "palm_centre", "palm_base"]
PALM_IDS = [0, 5, 9, 13, 17]
TASK_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")


def metric_landmarks(lm_img, lm_world, img_w, img_h, hfov_deg=60.0):
    """Camera-frame 3D landmarks (metres) from image + world landmarks."""
    f = 0.5 * img_w / math.tan(math.radians(hfov_deg) / 2)      # focal length, pixels
    uv = lm_img[:, :2] * [img_w, img_h]
    A = lm_world[:, :2] - lm_world[:, :2].mean(0)
    B = uv - uv.mean(0)
    s = float((A * B).sum() / max((A * A).sum(), 1e-12))        # pixels per metre = f / Z
    Z = f / max(s, 1e-6)
    centre = np.array([(uv.mean(0)[0] - img_w / 2) * Z / f, (uv.mean(0)[1] - img_h / 2) * Z / f, Z])
    return lm_world - lm_world.mean(0) + centre


def profile_from_landmarks(lm: np.ndarray, joint: str = "pip") -> np.ndarray:
    """(21,3) landmarks -> (5,3) hand profile."""
    j = 10 if joint == "pip" else 11
    return np.stack([lm[12], lm[j], lm[9], lm[PALM_IDS].mean(axis=0), lm[0]])


class OneEuroFilter:
    """One Euro filter (Casiez et al., CHI 2012) for jitter-free, low-lag points."""

    def __init__(self, min_cutoff=1.0, beta=3.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = self.dx_prev = self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=float)
        if self.t_prev is None or t - self.t_prev > 0.5:      # first frame or hand re-appeared
            self.x_prev, self.dx_prev, self.t_prev = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(dx_hat, axis=-1, keepdims=True)
        tau = 1.0 / (2 * math.pi * cutoff)
        a = 1.0 / (1.0 + tau / dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


@dataclass
class HandObs:
    key: str                              # "Left" / "Right" (as seen in the mirrored view)
    score: float
    profile: np.ndarray                   # (5,3)  smoothed, normalised image coordinates
    landmarks: np.ndarray                 # (21,3) smoothed, normalised image coordinates
    pinch: float                          # thumb-tip to index-tip distance / hand size (image)
    profile3d: np.ndarray | None = None   # (5,3)  smoothed, metres, camera frame
    landmarks3d: np.ndarray | None = None # (21,3) smoothed, metres, camera frame
    world: np.ndarray | None = None       # (21,3) raw MediaPipe world landmarks (metres, hand-centred)
    aspect: float = 16 / 9                # image width / height


def _ensure_task_model(path: Path) -> str:
    if not path.exists():
        print(f"Downloading MediaPipe hand model to {path} ...")
        urllib.request.urlretrieve(TASK_MODEL_URL, path)
    return str(path)


class HandTracker:
    def __init__(self, max_hands=2, joint="pip", smooth=True, model_path=None,
                 det_conf=0.6, track_conf=0.5, hfov_deg=60.0):
        import mediapipe as mp
        self.mp, self.joint, self.smooth, self.hfov = mp, joint, smooth, hfov_deg
        self._f2d: dict[str, OneEuroFilter] = {}
        self._f3d: dict[str, OneEuroFilter] = {}
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self.backend = "solutions"
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=max_hands, model_complexity=1,
                min_detection_confidence=det_conf, min_tracking_confidence=track_conf)
        else:
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            path = model_path or _ensure_task_model(Path(__file__).with_name("hand_landmarker.task"))
            opts = vision.HandLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=path),
                running_mode=vision.RunningMode.VIDEO, num_hands=max_hands,
                min_hand_detection_confidence=det_conf, min_hand_presence_confidence=0.5,
                min_tracking_confidence=track_conf)
            self.backend = "tasks"
            self._hands = vision.HandLandmarker.create_from_options(opts)

    def process(self, frame_bgr: np.ndarray, t_ms: int) -> list[HandObs]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        raw = []
        if self.backend == "solutions":
            rgb.flags.writeable = False
            res = self._hands.process(rgb)
            if res.multi_hand_landmarks:
                worlds = getattr(res, "multi_hand_world_landmarks", None) or [None] * len(res.multi_hand_landmarks)
                for lms, hd, wl in zip(res.multi_hand_landmarks, res.multi_handedness, worlds):
                    lm = np.array([[p.x, p.y, p.z] for p in lms.landmark])
                    wlm = None if wl is None else np.array([[p.x, p.y, p.z] for p in wl.landmark])
                    c = hd.classification[0]
                    raw.append((c.label, c.score, lm, wlm))
        else:
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            res = self._hands.detect_for_video(img, int(t_ms))
            worlds = getattr(res, "hand_world_landmarks", None) or [None] * len(res.hand_landmarks)
            for lms, hd, wl in zip(res.hand_landmarks, res.handedness, worlds):
                lm = np.array([[p.x, p.y, p.z] for p in lms])
                wlm = None if wl is None else np.array([[p.x, p.y, p.z] for p in wl])
                raw.append((hd[0].category_name, hd[0].score, lm, wlm))

        img_h, img_w = frame_bgr.shape[:2]
        t = t_ms / 1000.0
        hands, seen = [], set()
        for label, score, lm, wlm in raw:
            key = label if label not in seen else label + "2"
            seen.add(key)
            lm_s = self._f2d.setdefault(key, OneEuroFilter())(lm, t) if self.smooth else lm
            size = np.linalg.norm((lm[0, :2] - lm[9, :2]) * [img_w / img_h, 1]) + 1e-6
            pinch = float(np.linalg.norm((lm[4, :2] - lm[8, :2]) * [img_w / img_h, 1]) / size)
            lm3 = prof3d = None
            if wlm is not None:
                lm3 = metric_landmarks(lm, wlm, img_w, img_h, self.hfov)
                if self.smooth:     # depth is the noisiest axis: smooth harder
                    lm3 = self._f3d.setdefault(key, OneEuroFilter(min_cutoff=0.6, beta=4.0))(lm3, t)
                prof3d = profile_from_landmarks(lm3, self.joint)
            hands.append(HandObs(key, float(score), profile_from_landmarks(lm_s, self.joint), lm_s, pinch,
                                 prof3d, lm3, wlm, img_w / img_h))
        return hands
