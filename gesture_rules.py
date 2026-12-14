"""
gesture_rules.py
Hand-gesture grammar for drawing and editing sketch strokes with a webcam.

Poses are recognised per hand from MediaPipe landmarks (metric world
landmarks when available, so they do not depend on hand size or distance),
then debounced: a pose counts only after it has been held for a few frames.

RULES (see GESTURE_RULES.md)
  1 Draw ............ POINT  (index finger only): ink follows the index fingertip
  2 Stop drawing .... OPEN palm (or any other pose, or hand out of view): pen up
    Finish + match .. THUMBS-UP held 1 s
  3 Erase a stroke .. V (index + middle) over a stroke, hold 0.5 s
    Undo last ....... FIST held 0.6 s;  keep holding to 2 s = clear all
  4 Reshape ......... PINCH (thumb + index tips) on a stroke, drag, release
    Move a stroke ... GRAB  (thumb touches index + middle tips) on a stroke, drag, release
  5 Small details ... THREE fingers held 0.8 s toggles DETAIL mode; draw with POINT:
                      motion x0.35, thin line, start/end snap to nearby strokes
  6 Resize sketch ... both hands PINCH, move hands apart / together
    Resize stroke ... GRAB a stroke with one hand, PINCH with the other, change hand distance
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------- tunables
@dataclass
class RuleConfig:
    debounce_frames: int = 4       # frames a pose must persist (about 0.13 s at 30 fps)
    hold_undo: float = 0.6         # s, fist
    hold_clear: float = 2.0        # s, fist
    hold_match: float = 1.0        # s, thumbs-up
    hold_detail: float = 0.8       # s, three fingers
    erase_dwell: float = 0.5       # s, V over the same stroke
    edit_delay: float = 0.25       # s, pinch/grab before an edit starts (lets two-hand resize win)
    grab_radius: float = 45.0      # px, how close a pinch/grab must be to a stroke
    erase_radius: float = 28.0     # px
    warp_sigma: float = 60.0       # px of arc length, soft reshape falloff
    detail_gain: float = 0.35      # canvas motion per hand motion in DETAIL mode
    snap_radius: float = 25.0      # px, DETAIL strokes snap start/end to nearby strokes
    min_stroke_len: float = 15.0   # px, shorter strokes are discarded as accidental
    trim_end: int = 1              # points dropped at a stroke end
    min_step: float = 2.0          # px between recorded points (1 in DETAIL mode)
    scale_limits: tuple = (0.2, 5.0)


RULES = [  # (pose, task, how) shown on the webcam HUD and in the README
    ("POINT", "1 Draw", "index finger only - ink follows the fingertip"),
    ("OPEN", "2 Stop drawing", "open palm (pen up) / hand out of view"),
    ("THUMBS_UP", "2 Finish + match", "thumbs-up, hold 1 s"),
    ("VEE", "3 Erase stroke", "V over a stroke, hold 0.5 s"),
    ("FIST", "3 Undo / clear", "fist 0.6 s = undo, 2 s = clear all"),
    ("PINCH", "4 Reshape", "pinch on a stroke, drag, release"),
    ("GRAB", "4 Move stroke", "thumb on index+middle tips, drag"),
    ("THREE", "5 Detail mode", "3 fingers, hold 0.8 s (toggle)"),
    ("PINCH2", "6 Resize sketch", "pinch with both hands, spread/close"),
    ("GRAB+PINCH", "6 Resize stroke", "grab stroke + pinch other hand"),
]

FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}


# ----------------------------------------------------------------------------- pose recognition
def _angle(a, b, c):
    v1, v2 = a - b, c - b
    cosv = float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosv))))


def hand_points(h):
    """Landmarks for pose tests: metric world landmarks if present, else aspect-corrected image ones."""
    if getattr(h, "world", None) is not None:
        return np.asarray(h.world, float)
    P = np.asarray(h.landmarks, float).copy()
    P[:, 0] *= getattr(h, "aspect", 16 / 9)
    P[:, 2] *= getattr(h, "aspect", 16 / 9)
    return P


def finger_states(P):
    palm = np.linalg.norm(P[9] - P[0]) + 1e-9
    ext = {}
    for name, (m, p, d, t) in FINGERS.items():
        straight = _angle(P[m], P[p], P[t]) > 140
        far = np.linalg.norm(P[t] - P[0]) > 1.1 * np.linalg.norm(P[p] - P[0])
        ext[name] = bool(straight and far)
    ext["thumb"] = bool(_angle(P[2], P[3], P[4]) > 140 and np.linalg.norm(P[4] - P[5]) > 0.6 * palm)
    return ext, palm


def classify_pose(h, was_pinching=False):
    """-> (pose, pinching). Poses: POINT VEE THREE OPEN FIST THUMBS_UP PINCH GRAB OTHER."""
    P = hand_points(h)
    ext, palm = finger_states(P)
    d_pinch = np.linalg.norm(P[4] - P[8]) / palm
    pinching = d_pinch < (0.42 if was_pinching else 0.28)
    index_out = (np.linalg.norm(P[8] - P[0]) > 1.0 * palm         # a fist is not a pinch:
                 and _angle(P[5], P[6], P[8]) > 100)                 # index only partly bent
    if pinching and index_out:
        middle_on = (np.linalg.norm(P[4] - P[12]) / palm < 0.45
                     and np.linalg.norm(P[12] - P[0]) > 1.0 * palm)
        return ("GRAB" if middle_on else "PINCH"), True
    fingers = (ext["index"], ext["middle"], ext["ring"], ext["pinky"])
    if not any(fingers):
        img = np.asarray(h.landmarks)
        thumb_up = ext["thumb"] and img[4, 1] < img[3, 1] < img[2, 1] and img[4, 1] < img[5, 1]
        return ("THUMBS_UP" if thumb_up else "FIST"), False
    pose = {(1, 0, 0, 0): "POINT", (1, 1, 0, 0): "VEE", (1, 1, 1, 0): "THREE",
            (1, 1, 1, 1): "OPEN"}.get(tuple(int(f) for f in fingers), "OTHER")
    return pose, False


class PoseDebouncer:
    def __init__(self, frames=4):
        self.frames = frames
        self.cand, self.count = "NONE", 0
        self.stable, self.since = "NONE", 0.0

    def update(self, raw, t):
        if raw == self.cand:
            self.count += 1
        else:
            self.cand, self.count = raw, 1
        if self.cand != self.stable and self.count >= self.frames:
            self.stable, self.since = self.cand, t
        return self.stable, t - self.since


# ----------------------------------------------------------------------------- stroke helpers
def _arclen(P):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def fit_3d(stroke):
    """Affine map canvas (u, v) -> 3D (X, Y), so canvas edits can be mirrored in 3D."""
    P, Q = np.asarray(stroke["points"], float), np.asarray(stroke.get("points3d", []), float)
    if len(P) < 3 or len(Q) != len(P):
        stroke.pop("_A", None)
        return
    stroke["_A"] = np.linalg.lstsq(np.c_[P, np.ones(len(P))], Q[:, :2], rcond=None)[0]


def sync_3d(stroke):
    if "_A" in stroke:
        P = np.asarray(stroke["points"], float)
        Q = np.asarray(stroke["points3d"], float)
        Q[:, :2] = np.c_[P, np.ones(len(P))] @ stroke["_A"]
        stroke["points3d"] = Q.tolist()


@dataclass
class HandState:
    deb: PoseDebouncer
    pinching: bool = False
    raw: str = "NONE"            # pose seen this frame (before debouncing)
    pose: str = "NONE"
    mode: str = "idle"           # idle hover draw erase warp move hold
    stroke: dict | None = None   # stroke being drawn
    target: dict | None = None   # stroke being erased / edited
    orig: np.ndarray | None = None
    weights: np.ndarray | None = None
    start: np.ndarray | None = None
    anchor: tuple | None = None  # DETAIL: (raw canvas, snapped canvas, raw 3D)
    since: float = 0.0
    held: float = 0.0
    fired: set = field(default_factory=set)
    cursor: np.ndarray | None = None
    progress: tuple | None = None   # (label, 0..1)
    label: str = ""


# ----------------------------------------------------------------------------- editor
class GestureEditor:
    def __init__(self, to_canvas, cfg: RuleConfig | None = None):
        self.to_canvas = to_canvas
        self.cfg = cfg or RuleConfig()
        self.strokes: list[dict] = []
        self.active: dict[str, dict] = {}
        self.states: dict[str, HandState] = {}
        self.detail = False
        self.scale = None             # two-hand resize state
        self.highlights = []          # [(stroke, kind)]
        self.message = ""

    # -- public actions (also bound to keys) ----------------------------------
    def undo(self):
        if self.strokes:
            self.strokes.pop()
            self.message = "undo: last stroke removed"

    def clear(self):
        self.strokes.clear()
        self.message = "cleared all strokes"

    def toggle_detail(self):
        self.detail = not self.detail
        self.message = f"DETAIL mode {'ON' if self.detail else 'off'}"

    def finish_all(self):
        for k in list(self.states):
            self._end(k)

    # -- geometry --------------------------------------------------------------
    def _c(self, h, ids):
        return self.to_canvas(np.asarray(h.landmarks)[ids, :2]).mean(axis=0)

    def _nearest(self, p, exclude=None):
        best = (None, -1, np.inf)
        for s in self.strokes:
            if s is exclude:
                continue
            P = np.asarray(s["points"], float)
            if not len(P):
                continue
            d = np.linalg.norm(P - p, axis=1)
            j = int(d.argmin())
            if d[j] < best[2]:
                best = (s, j, float(d[j]))
        return best

    # -- main update -----------------------------------------------------------
    def update(self, hands, t, control="gesture", pen_on=False, draw_idx=0):
        """Process one frame. Returns a list of events (e.g. 'match')."""
        events = []
        self.highlights = []
        seen = {h.key for h in hands}
        for k in list(self.states):
            if k not in seen:
                self._end(k)
                self.states[k].pose, self.states[k].cursor = "NONE", None
        for h in hands:
            st = self.states.setdefault(h.key, HandState(PoseDebouncer(self.cfg.debounce_frames)))
            raw, st.pinching = classify_pose(h, st.pinching)
            st.raw = raw
            pose, held = st.deb.update(raw, t)
            if pose != st.pose:
                self._end(h.key)
                st.pose, st.fired, st.since = pose, set(), t
            st.held = held

        if control != "gesture":                       # SPACE / pinch pen modes: drawing only
            for h in hands:
                st = self.states[h.key]
                down = pen_on if control == "space" else st.pinching
                p = self.to_canvas(np.asarray(h.profile)[[draw_idx], :2])[0]
                p3 = None if h.profile3d is None else np.asarray(h.profile3d)[draw_idx]
                if down:
                    self._draw(h.key, st, p, p3)
                else:
                    self._end(h.key)
                    st.cursor, st.mode, st.label = p, "hover", "pen up"
            return events

        handled = self._two_hand(hands, t)
        for h in hands:
            if h.key not in handled:
                self._single(h, self.states[h.key], t, events)
        return events

    # -- two-hand resize -------------------------------------------------------
    def _two_hand(self, hands, t):
        by = {h.key: h for h in hands}
        pinch = [k for k in by if self.states[k].pose == "PINCH"]
        grab = [k for k in by if self.states[k].pose == "GRAB" and self.states[k].mode == "move"]
        kind = None
        if len(pinch) == 2:
            kind, keys = "all", pinch
        elif len(grab) == 1 and len(pinch) == 1:
            kind, keys = "stroke", [grab[0], pinch[0]]
        if kind is None:
            if self.scale is not None:
                for s in self.scale["strokes"]:
                    fit_3d(s) if "_A" not in s else sync_3d(s)
                self.message = f"resized x{self.scale['s']:.2f}"
                self.scale = None
            return set()
        if self.scale is not None and any(self.states[k].raw != self.states[k].pose for k in keys):
            return set(keys)                 # a hand is changing pose: freeze
        a, b = (self._c(by[k], [4, 8]) for k in keys)
        if self.scale is None or self.scale["kind"] != kind:
            if kind == "all":
                for k in keys:
                    self._end(k)
                strokes = list(self.strokes)
            else:
                strokes = [self.states[keys[0]].target]
            for s in strokes:
                if "_A" not in s:
                    fit_3d(s)
            self.scale = dict(kind=kind, d0=max(np.linalg.norm(a - b), 1.0), m0=(a + b) / 2,
                              strokes=strokes, orig=[np.asarray(s["points"], float) for s in strokes],
                              c0=None if kind == "all" else np.asarray(strokes[0]["points"], float).mean(0), s=1.0)
        sc = self.scale
        s = float(np.clip(np.linalg.norm(a - b) / sc["d0"], *self.cfg.scale_limits))
        sc["s"] = s
        if kind == "all":
            m = (a + b) / 2
            for st_, P in zip(sc["strokes"], sc["orig"]):
                st_["points"] = ((P - sc["m0"]) * s + m).tolist()
        else:
            st_ = sc["strokes"][0]
            st_["points"] = ((sc["orig"][0] - sc["c0"]) * s + sc["c0"]).tolist()
        for st_ in sc["strokes"]:
            sync_3d(st_)
            self.highlights.append((st_, "scale"))
        if kind == "stroke":                 # the grabbing hand continues moving from here
            g = self.states[keys[0]]
            g.orig, g.start = np.asarray(sc["strokes"][0]["points"], float), a.copy()
        for k, p in zip(keys, (a, b)):
            hs = self.states[k]
            hs.fired.add("scaled")
            if kind == "all" or k == keys[1]:
                hs.cursor, hs.mode, hs.label = p, "scale", f"resize x{s:.2f}"
            else:
                hs.cursor, hs.label = p, f"holding stroke x{s:.2f}"
        return set(keys)

    # -- one hand --------------------------------------------------------------
    def _single(self, h, st, t, events):
        cfg, pose, held = self.cfg, st.pose, st.held
        if st.raw != pose and st.mode in ("draw", "warp", "move", "erase"):
            st.label = "..."                 # pose changing: freeze until it is settled
            return
        st.progress = None
        if pose == "POINT":
            p3 = None if h.landmarks3d is None else np.asarray(h.landmarks3d)[8]
            self._draw(h.key, st, self._c(h, [8]), p3)
        elif pose == "VEE":
            self._erase(st, self._c(h, [8, 12]), t)
        elif pose in ("PINCH", "GRAB"):
            self._edit(st, self._c(h, [4, 8] if pose == "PINCH" else [4, 8, 12]), pose, held)
        elif pose == "FIST":
            st.cursor, st.mode = self._c(h, [0, 9]), "hold"
            if held >= cfg.hold_undo and "undo" not in st.fired:
                st.fired.add("undo")
                self.undo()
            if held >= cfg.hold_clear and "clear" not in st.fired and self.strokes:
                st.fired.add("clear")
                self.clear()
            if "undo" not in st.fired:
                st.progress, st.label = ("undo", held / cfg.hold_undo), "undo..."
            elif "clear" not in st.fired:
                st.progress, st.label = ("clear all", (held - cfg.hold_undo) / (cfg.hold_clear - cfg.hold_undo)), "keep holding = clear all"
            else:
                st.label = "cleared"
        elif pose == "THUMBS_UP":
            st.cursor, st.mode = self._c(h, [4]), "hold"
            if held >= cfg.hold_match and "match" not in st.fired:
                st.fired.add("match")
                self.finish_all()
                events.append("match")
            st.progress = None if "match" in st.fired else ("match", held / cfg.hold_match)
            st.label = "matching" if "match" in st.fired else "finish + match..."
        elif pose == "THREE":
            st.cursor, st.mode = self._c(h, [12]), "hold"
            if held >= cfg.hold_detail and "detail" not in st.fired:
                st.fired.add("detail")
                self.toggle_detail()
            st.progress = None if "detail" in st.fired else ("detail mode", held / cfg.hold_detail)
            st.label = "detail toggled" if "detail" in st.fired else "toggle detail..."
        else:                                            # OPEN, OTHER: pen up, hover
            st.cursor, st.mode, st.label = self._c(h, [8]), "hover", "pen up"

    def _draw(self, key, st, p, p3):
        cfg = self.cfg
        if st.stroke is None:
            snapped = p
            if self.detail:
                s, j, d = self._nearest(p)
                if s is not None and d < cfg.snap_radius:
                    snapped = np.asarray(s["points"][j], float)
            st.anchor = (p.copy(), snapped, None if p3 is None else np.asarray(p3, float).copy())
            st.stroke = {"hand": key, "points": [], "points3d": [], "detail": self.detail}
            self.active[key] = st.stroke
        raw0, snap0, raw3 = st.anchor
        q = snap0 + cfg.detail_gain * (p - raw0) if st.stroke["detail"] else p
        P = st.stroke["points"]
        if not P or np.linalg.norm(q - P[-1]) > (1.0 if st.stroke["detail"] else cfg.min_step):
            P.append([float(q[0]), float(q[1])])
            if p3 is not None:
                q3 = np.asarray(p3, float)
                if st.stroke["detail"] and raw3 is not None:
                    q3 = raw3 + cfg.detail_gain * (q3 - raw3)
                st.stroke["points3d"].append(q3.tolist())
        st.cursor, st.mode = q, "draw"
        st.label = "drawing (detail)" if st.stroke["detail"] else "drawing"

    def _erase(self, st, c, t):
        s, _, d = self._nearest(c)
        st.cursor, st.mode, st.label = c, "erase", "eraser"
        if s is None or d > self.cfg.erase_radius:
            st.target = None
            return
        if st.target is not s:
            st.target, st.since = s, t
        frac = (t - st.since) / self.cfg.erase_dwell
        self.highlights.append((s, "erase"))
        st.progress = ("erase", frac)
        if frac >= 1.0:
            self.strokes.remove(s)
            st.target = None
            self.message = "stroke erased"

    def _edit(self, st, c, pose, held):
        st.cursor = c
        if "scaled" in st.fired and st.mode not in ("warp", "move"):
            st.mode, st.label = "hover", "release pinch"
            return
        if st.mode not in ("warp", "move", "edit_none"):
            if held < self.cfg.edit_delay:
                st.mode, st.label = "hover", "pinch..."
                return
            s, j, d = self._nearest(c)
            if s is None or d > self.cfg.grab_radius:
                st.mode, st.label = "edit_none", "no stroke here"
                return
            P = np.asarray(s["points"], float)
            if "_A" not in s:
                fit_3d(s)
            st.target, st.orig, st.start = s, P, c.copy()
            if pose == "PINCH":
                arc = _arclen(P)
                st.weights = np.exp(-((arc - arc[j]) ** 2) / (2 * self.cfg.warp_sigma ** 2))[:, None]
                st.mode = "warp"
            else:
                st.weights, st.mode = np.ones((len(P), 1)), "move"
        if st.mode == "edit_none" or st.target not in self.strokes:
            st.mode, st.label = "edit_none", "no stroke here"
            return
        st.target["points"] = (st.orig + st.weights * (c - st.start)).tolist()
        sync_3d(st.target)
        self.highlights.append((st.target, st.mode))
        st.label = "reshaping" if st.mode == "warp" else "moving stroke"

    def _end(self, key):
        """End whatever the hand was doing (pen up / release)."""
        st = self.states.get(key)
        if st is None:
            return
        if st.stroke is not None:
            s = st.stroke
            self.active.pop(key, None)
            st.stroke = None
            n = self.cfg.trim_end
            if len(s["points"]) > n + 2:
                s["points"] = s["points"][:-n]
                if len(s["points3d"]) > n:
                    s["points3d"] = s["points3d"][:-n]
            P = np.asarray(s["points"], float)
            if len(P) >= 2 and _arclen(P)[-1] >= self.cfg.min_stroke_len * (0.4 if s["detail"] else 1.0):
                if s["detail"]:                           # snap the end onto a nearby stroke
                    o, j, d = self._nearest(P[-1])
                    if o is not None and d < self.cfg.snap_radius:
                        s["points"][-1] = list(o["points"][j])
                fit_3d(s)
                self.strokes.append(s)
        if st.mode in ("warp", "move") and st.target is not None:
            sync_3d(st.target)
        st.mode, st.target, st.orig, st.weights, st.anchor = "idle", None, None, None, None
