"""
viz.py
OpenCV drawing: webcam overlay, sketch window, correspondence window.
"""
from __future__ import annotations

import math

import numpy as np
import cv2

from cad_models import project, view_direction, view_rotation

_PALETTE_RGB = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
                (140, 86, 75), (227, 119, 194), (23, 190, 207), (188, 189, 34), (0, 0, 128),
                (128, 128, 0), (255, 0, 255)]
HAND_COLOURS = {"Right": (200, 80, 20), "Left": (20, 130, 230)}     # BGR
PROFILE_CHAIN = [4, 3, 2, 1, 0]   # palm_base -> palm_centre -> knuckle -> joint -> tip
FONT = cv2.FONT_HERSHEY_SIMPLEX


def part_colour(k):
    r, g, b = _PALETTE_RGB[k % len(_PALETTE_RGB)]
    return (b, g, r)


def hand_colour(key):
    return HAND_COLOURS.get(key.rstrip("2"), (40, 160, 40))


def put(img, text, org, scale=0.55, colour=(30, 30, 30), thick=1):
    cv2.putText(img, text, (int(org[0]), int(org[1])), FONT, scale, colour, thick, cv2.LINE_AA)


def _to_px(p, cx, cy, S):
    p = np.asarray(p, dtype=float)
    return np.stack([cx + p[:, 0] * S, cy - p[:, 1] * S], 1).round().astype(np.int32)


def _stroke_points(st):
    return np.asarray(st["points"] if isinstance(st, dict) else st, dtype=float)


# --------------------------------------------------------------------------- live windows
def draw_webcam(frame, hands, pen_states, draw_idx, status_lines, area=None):
    """area: (x0, y0, x1, y1) normalised drawing area, shown as a rectangle."""
    img = frame.copy()
    h, w = img.shape[:2]
    if area is not None:
        x0, y0, x1, y1 = area
        cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 220, 255), 1, cv2.LINE_AA)
    for hobs in hands:
        pts = (hobs.profile[:, :2] * [w, h]).round().astype(np.int32)
        col = hand_colour(hobs.key)
        cv2.polylines(img, [pts[PROFILE_CHAIN].reshape(-1, 1, 2)], False, col, 3, cv2.LINE_AA)
        for j, p in enumerate(pts):
            cv2.circle(img, tuple(int(v) for v in p), 7 if j == draw_idx else 4,
                       (0, 0, 255) if j == draw_idx else col, -1, cv2.LINE_AA)
        state = "PEN DOWN" if pen_states.get(hobs.key) else "pen up"
        put(img, f"{hobs.key}: {state}  pinch={hobs.pinch:.2f}", pts[4] + [10, 25], 0.55, col, 2)
    for i, line in enumerate(status_lines):
        put(img, line, (10, 25 + 24 * i), 0.6, (0, 255, 255), 2)
    return img


def draw_sketch(size, strokes, active=None, hands=(), draw_idx=0, pen_states=None, message="",
                to_canvas=None):
    """to_canvas maps normalised image points (N,2) to canvas pixels."""
    W, H = size
    if to_canvas is None:
        def to_canvas(q):
            return np.asarray(q)[:, :2] * [W, H]
    img = np.full((H, W, 3), 255, np.uint8)
    for st in list(strokes) + list((active or {}).values()):
        pts = _stroke_points(st)
        if len(pts) >= 2:
            col = hand_colour(st["hand"]) if isinstance(st, dict) else (40, 40, 40)
            cv2.polylines(img, [pts.round().astype(np.int32).reshape(-1, 1, 2)], False, col, 3, cv2.LINE_AA)
    for hobs in hands:
        prof = to_canvas(hobs.profile[:, :2]).round().astype(np.int32)
        cv2.polylines(img, [prof[PROFILE_CHAIN].reshape(-1, 1, 2)], False, (205, 205, 205), 2, cv2.LINE_AA)
        c = tuple(int(v) for v in prof[draw_idx])
        if (pen_states or {}).get(hobs.key):
            cv2.circle(img, c, 7, hand_colour(hobs.key), -1, cv2.LINE_AA)
        else:
            cv2.circle(img, c, 9, hand_colour(hobs.key), 2, cv2.LINE_AA)
    put(img, f"strokes: {len(strokes)}   {message}", (10, 25), 0.6, (60, 60, 60), 1)
    put(img, "SPACE pen | U undo | C clear | M match | S save | Q quit", (10, H - 12), 0.5, (120, 120, 120), 1)
    return img


# --------------------------------------------------------------------------- gesture editor views
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
MODE_COLOURS = {"draw": (40, 40, 40), "hover": (150, 150, 150), "erase": (40, 40, 220), "warp": (0, 140, 255),
                "move": (220, 120, 0), "scale": (60, 170, 60), "hold": (160, 60, 160), "edit_none": (150, 150, 150)}
HIGHLIGHT = {"erase": (60, 60, 235), "warp": (0, 160, 255), "move": (230, 140, 30), "scale": (60, 180, 60)}


def _ring(img, c, frac, colour, r=24, label=None):
    c = tuple(int(v) for v in c)
    cv2.circle(img, c, r, (225, 225, 225), 4, cv2.LINE_AA)
    cv2.ellipse(img, c, (r, r), -90, 0, 360 * float(np.clip(frac, 0, 1)), colour, 4, cv2.LINE_AA)
    if label:
        put(img, label, (c[0] + r + 6, c[1] + 5), 0.5, colour, 1)


def _panel(img, x0, y0, x1, y1, alpha=0.55):
    sub = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = (sub * (1 - alpha)).astype(np.uint8)


def draw_webcam_hud(frame, hands, editor, area=None, status_lines=(), rules=None):
    """Webcam view: hand skeletons, current pose / action per hand, hold progress, rules panel."""
    img = frame.copy()
    h, w = img.shape[:2]
    if area is not None:
        x0, y0, x1, y1 = area
        cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 220, 255), 2, cv2.LINE_AA)
    active_poses = set()
    for hobs in hands:
        st = editor.states.get(hobs.key)
        L = (np.asarray(hobs.landmarks)[:, :2] * [w, h]).round().astype(np.int32)
        col = hand_colour(hobs.key)
        for a, b in HAND_EDGES:
            cv2.line(img, tuple(L[a]), tuple(L[b]), (230, 230, 230), 2, cv2.LINE_AA)
        prof = (np.asarray(hobs.profile)[:, :2] * [w, h]).round().astype(np.int32)
        cv2.polylines(img, [prof[PROFILE_CHAIN].reshape(-1, 1, 2)], False, col, 3, cv2.LINE_AA)
        for p in L[[4, 8, 12, 16, 20]]:
            cv2.circle(img, tuple(p), 5, col, -1, cv2.LINE_AA)
        if st is None:
            continue
        if st.mode != "scale" and "scaled" not in st.fired:
            active_poses.add(st.pose)
        if st.mode == "scale":
            active_poses.add("PINCH2" if editor.scale and editor.scale["kind"] == "all" else "GRAB+PINCH")
        tag = f"{hobs.key}: {st.pose}  -  {st.label}"
        org = (int(L[0][0]) - 60, int(L[0][1]) + 40)
        cv2.putText(img, tag, org, FONT, 0.75, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, tag, org, FONT, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        if st.progress:
            _ring(img, L[9], st.progress[1], (0, 220, 255), 34, st.progress[0])
    if rules:
        x0, y0 = 10, 10
        rh = 26
        _panel(img, x0, y0, x0 + 470, y0 + 40 + rh * len(rules))
        put(img, "GESTURE RULES", (x0 + 10, y0 + 26), 0.65, (0, 220, 255), 2)
        for i, (pose, task, how) in enumerate(rules):
            y = y0 + 40 + rh * i + 18
            on = pose in active_poses
            colour = (80, 255, 120) if on else (235, 235, 235)
            if on:
                cv2.rectangle(img, (x0 + 4, y - 18), (x0 + 466, y + 7), (40, 90, 40), -1)
            put(img, f"{task:<16}", (x0 + 10, y), 0.5, colour, 2 if on else 1)
            put(img, how, (x0 + 160, y), 0.45, colour, 1)
    for i, line in enumerate(status_lines):
        cv2.putText(img, line, (10, h - 15 - 26 * i), FONT, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, line, (10, h - 15 - 26 * i), FONT, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    if editor.detail:
        put(img, "DETAIL MODE", (w - 230, 40), 0.9, (0, 200, 255), 2)
    return img


def draw_editor(size, editor, message=""):
    """Sketch canvas for the gesture editor: strokes, highlights and one tool cursor per hand."""
    W, H = size
    img = np.full((H, W, 3), 255, np.uint8)
    hl = {id(s): k for s, k in editor.highlights}
    for s in list(editor.strokes) + list(editor.active.values()):
        P = np.asarray(s["points"], float)
        if len(P) < 2:
            continue
        q = P.round().astype(np.int32).reshape(-1, 1, 2)
        if id(s) in hl:
            cv2.polylines(img, [q], False, HIGHLIGHT[hl[id(s)]], 9, cv2.LINE_AA)
        col = hand_colour(s.get("hand", "Right"))
        if s.get("detail"):
            col = tuple(int(v * 0.6) for v in col)
        cv2.polylines(img, [q], False, col, 2 if s.get("detail") else 3, cv2.LINE_AA)
    cfg = editor.cfg
    for key, st in editor.states.items():
        if st.cursor is None or st.pose == "NONE":
            continue
        c = tuple(int(v) for v in st.cursor)
        col = MODE_COLOURS.get(st.mode, (150, 150, 150))
        if st.mode == "draw":
            cv2.circle(img, c, 5, hand_colour(key), -1, cv2.LINE_AA)
        elif st.mode == "erase":
            r = int(cfg.erase_radius)
            cv2.rectangle(img, (c[0] - r, c[1] - r), (c[0] + r, c[1] + r), col, 2, cv2.LINE_AA)
        elif st.mode == "warp":
            cv2.circle(img, c, int(cfg.warp_sigma), col, 1, cv2.LINE_AA)
            cv2.circle(img, c, 6, col, -1, cv2.LINE_AA)
        elif st.mode == "move":
            cv2.drawMarker(img, c, col, cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
        elif st.mode == "scale":
            cv2.circle(img, c, 8, col, 2, cv2.LINE_AA)
        else:
            cv2.circle(img, c, 10, col, 2, cv2.LINE_AA)
        if st.progress:
            _ring(img, c, st.progress[1], col, 22, st.progress[0])
        if st.mode in ("draw", "hover", "erase", "warp", "move", "edit_none", "hold"):
            put(img, st.label, (c[0] + 14, c[1] - 14), 0.45, (110, 110, 110))
    if editor.scale is not None:
        hands_c = [st.cursor for st in editor.states.values() if "scaled" in st.fired and st.cursor is not None]
        if len(hands_c) == 2:
            a, b = (tuple(int(v) for v in p) for p in hands_c)
            cv2.line(img, a, b, MODE_COLOURS["scale"], 1, cv2.LINE_AA)
            mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
            put(img, f"x{editor.scale['s']:.2f}", (mid[0] + 8, mid[1] - 8), 0.7, MODE_COLOURS["scale"], 2)
    if editor.detail:
        put(img, f"DETAIL MODE  (motion x{cfg.detail_gain}, thin lines, snapping)  -  3 fingers to exit",
            (10, 52), 0.55, (0, 140, 255), 2)
        drawing = [st.cursor for st in editor.states.values() if st.mode == "draw" and st.cursor is not None]
        if drawing:                                             # magnifier
            c = drawing[0].astype(int)
            r, z = 60, 3
            x0, y0 = int(np.clip(c[0] - r, 0, W - 2 * r)), int(np.clip(c[1] - r, 0, H - 2 * r))
            crop = img[y0:y0 + 2 * r, x0:x0 + 2 * r].copy()
            mag = cv2.resize(crop, (2 * r * z, 2 * r * z), interpolation=cv2.INTER_LINEAR)
            X0, Y0 = W - 2 * r * z - 10, 70
            img[Y0:Y0 + 2 * r * z, X0:X0 + 2 * r * z] = mag
            cv2.rectangle(img, (X0, Y0), (X0 + 2 * r * z, Y0 + 2 * r * z), (0, 140, 255), 2)
    put(img, f"strokes: {len(editor.strokes)}   {editor.message}   {message}", (10, 25), 0.6, (60, 60, 60), 1)
    put(img, "point=draw  palm=pen up  V=erase  fist=undo  pinch=reshape  grab=move  3 fingers=detail  "
             "2-hand pinch=resize  thumbs-up=match", (10, H - 12), 0.4, (130, 130, 130), 1)
    return img


# --------------------------------------------------------------------------- 3D sketch window
def _cam_to_display(P):
    """Camera frame (X right, Y down, Z away) -> display frame (x right, y up, z towards viewer)."""
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    return P * [1.0, -1.0, -1.0]


def draw_sketch3d(strokes, active=None, hands=(), az=25.0, el=15.0, size=(720, 720), message="", fitted=None):
    """Rotatable 3D view of the gesture strokes (points3d, metres, camera frame).
    fitted: a Match3DResult, whose CAD model is drawn where it was fitted to the strokes."""
    W, H = size
    img = np.full((H, W, 3), 250, np.uint8)
    overlay = []
    if fitted is not None:
        hit = {fitted.model.parts.index(r["part"]) for r in fitted.parts if r["share"] > 0.02}
        overlay = [(_cam_to_display(p), k, k in hit) for p, k in fitted.overlay_camera()]
    items = []
    for st in list(strokes) + list((active or {}).values()):
        if isinstance(st, dict) and len(st.get("points3d", [])) >= 2:
            items.append((_cam_to_display(st["points3d"]), hand_colour(st.get("hand", "Right"))))
    live = [(_cam_to_display(h.profile3d), hand_colour(h.key)) for h in hands
            if getattr(h, "profile3d", None) is not None]
    pts = [p for p, _ in items] + [p for p, _ in live] + [p for p, _, _ in overlay]
    put(img, "3D gesture  (drag = rotate | R auto-rotate | 0 reset view)", (10, 24), 0.55, (60, 60, 60))
    if not pts:
        put(img, "no 3D data yet: draw with the webcam (needs MediaPipe world landmarks)", (10, H // 2), 0.5,
            (120, 120, 120))
        return img
    allp = np.vstack(pts)
    lo, hi = allp.min(0), allp.max(0)
    ctr = (lo + hi) / 2
    span = max(float((hi - lo).max()), 0.05)
    R = view_rotation(az, el)
    S = 0.7 * min(W, H) / span
    cx, cy = W / 2, H / 2 + 20

    def px(P):
        return _to_px(project(P - ctr, R) * S, cx, cy, 1.0)

    # floor grid under the strokes (y = lowest point), 5 cm cells
    y0, cell = lo[1], 0.05
    n = int(np.ceil(span / 2 / cell)) + 1
    for i in range(-n, n + 1):
        a = np.array([[i * cell, y0, -n * cell], [i * cell, y0, n * cell]]) + [ctr[0], 0, ctr[2]]
        b = np.array([[-n * cell, y0, i * cell], [n * cell, y0, i * cell]]) + [ctr[0], 0, ctr[2]]
        for seg in (a, b):
            q = px(seg)
            cv2.line(img, tuple(q[0]), tuple(q[1]), (228, 228, 228), 1, cv2.LINE_AA)
    for P, k, on in overlay:          # fitted CAD model under the strokes
        cv2.polylines(img, [px(P).reshape(-1, 1, 2)], False,
                      part_colour(k) if on else (190, 190, 190), 2 if on else 1, cv2.LINE_AA)
    if fitted is not None:
        put(img, f"fitted CAD: {fitted.model.name}  (3D match, p={fitted.ranking[0]['prob']:.2f})",
            (10, 72), 0.55, (80, 80, 80), 1)
    # shadows on the floor, then strokes with depth shading
    for P, col in items:
        sh = P.copy()
        sh[:, 1] = y0
        cv2.polylines(img, [px(sh).reshape(-1, 1, 2)], False, (205, 205, 205), 2, cv2.LINE_AA)
    for P, col in items:
        q = px(P)
        depth = (P - ctr) @ (R.T @ np.array([0.0, 0.0, 1.0]))     # towards the viewer > 0
        for j in range(len(q) - 1):
            k = 0.55 + 0.45 * float(np.clip(0.5 + depth[j] / span, 0, 1))
            c = tuple(int(255 - (255 - v) * k) for v in col)
            cv2.line(img, tuple(q[j]), tuple(q[j + 1]), c, 3, cv2.LINE_AA)
    for P, col in live:
        q = px(P)
        cv2.polylines(img, [q[PROFILE_CHAIN].reshape(-1, 1, 2)], False, (150, 150, 150), 2, cv2.LINE_AA)
        cv2.circle(img, tuple(q[0]), 5, col, -1, cv2.LINE_AA)
    # axes triad
    o = np.array([60.0, H - 60.0])
    for axis, name, col in ((np.eye(3)[0], "x", (60, 60, 220)), (np.eye(3)[1], "y", (60, 170, 60)),
                            (np.eye(3)[2], "z", (220, 120, 40))):
        d = project(axis[None], R)[0] * [1, -1] * 35
        cv2.arrowedLine(img, tuple(o.astype(int)), tuple((o + d).astype(int)), col, 2, cv2.LINE_AA, tipLength=0.2)
        put(img, name, o + d * 1.2, 0.45, col)
    ext = (hi - lo) * 100
    put(img, f"extent  x {ext[0]:.0f} cm   y {ext[1]:.0f} cm   depth {ext[2]:.0f} cm   az {az:.0f} el {el:.0f}",
        (10, H - 12), 0.5, (90, 90, 90))
    if message:
        put(img, message, (10, 48), 0.5, (90, 90, 90))
    return img


class OrbitControl:
    """Mouse-drag orbit for an OpenCV window, or for one region (x0, y0, x1, y1) of it."""

    def __init__(self, window, az=25.0, el=15.0, region=None):
        self.az0, self.el0 = az, el
        self.az, self.el, self.auto = az, el, False
        self._drag = None
        self.region = region
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, _):
        if self.region is not None and self._drag is None:
            x0, y0, x1, y1 = self.region
            if not (x0 <= x < x1 and y0 <= y < y1):
                return
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drag = (x, y, self.az, self.el)
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag = None
        elif event == cv2.EVENT_MOUSEMOVE and self._drag is not None:
            x0, y0, a0, e0 = self._drag
            self.az = a0 + 0.5 * (x - x0)
            self.el = float(np.clip(e0 + 0.5 * (y - y0), -85, 85))

    def step(self, dt):
        if self.auto and self._drag is None:
            self.az += 30.0 * dt

    def reset(self):
        self.az, self.el = self.az0, self.el0


# --------------------------------------------------------------------------- result window
def render_result(res, t=0.0, size=(1280, 720)):
    W, H = size
    img = np.full((H, W, 3), 255, np.uint8)
    is3d = getattr(res, "is3d", False)
    v = res.best.v3.view if is3d else res.best.view
    model, parts = res.model, res.model.parts
    top = res.ranking[0]
    put(img, f"{'3D' if is3d else '2D'} match: {model.name.upper()}   p = {top['prob']:.2f}   "
             f"view az={v.az:.0f} el={v.el:.0f}", (15, 30), 0.8, (20, 20, 20), 2)

    # ---- left: strokes aligned on the CAD model, coloured by corresponding part
    LW = 660
    cx, cy = LW / 2, 50 + (H - 140) / 2
    S = 0.85 * min(LW, H - 140)
    if is3d:          # 3D strokes on the CAD's 3D edges, swaying left-right to show depth
        v3 = res.best.v3
        Rs = view_rotation(30.0 * math.sin(0.7 * t), 10.0)

        def P2(X):
            return _to_px(project(X, Rs), cx, cy, S)

        for poly, _ in model.polylines(view_direction(v3.R)):
            cv2.polylines(img, [P2(v3.model_to_norm(poly)).reshape(-1, 1, 2)], False, (195, 195, 195), 1, cv2.LINE_AA)
        a, b = P2(res.best.aligned), P2(res.point_norm)
    else:
        for poly, _ in v.polylines:
            cv2.polylines(img, [_to_px(poly, cx, cy, S).reshape(-1, 1, 2)], False, (200, 200, 200), 1, cv2.LINE_AA)
        for c in v.sil_contours:
            cv2.polylines(img, [_to_px(c, cx, cy, S).reshape(-1, 1, 2)], False, (140, 140, 140), 1, cv2.LINE_AA)
        a = _to_px(res.best.aligned, cx, cy, S)
        b = _to_px(res.point_2d, cx, cy, S)
    for j in range(0, len(a), 3):
        if res.dist[j] < 4 * res.tau:
            cv2.line(img, tuple(a[j]), tuple(b[j]), (215, 215, 215), 1, cv2.LINE_AA)
    ids = res.sketch.stroke_ids
    for j in range(len(a) - 1):
        if ids[j] != ids[j + 1]:
            continue
        col = part_colour(res.point_part[j]) if res.dist[j] < 2 * res.tau else (0, 0, 0)
        cv2.line(img, tuple(a[j]), tuple(a[j + 1]), col, 3, cv2.LINE_AA)
    y = H - 80
    put(img, ("3D strokes on the CAD edges (swaying to show depth), coloured by part; black = off-model" if is3d else
              "Sketch strokes coloured by corresponding part (black = off-model)"), (15, y), 0.5, (90, 90, 90))
    x = 15
    for r in res.parts[:8]:
        k = parts.index(r["part"])
        label = f"{r['part']} {100 * r['share']:.0f}%"
        cv2.rectangle(img, (x, y + 14), (x + 14, y + 28), part_colour(k), -1)
        put(img, label, (x + 18, y + 26), 0.45)
        x += 30 + 8 * len(label)
        if x > LW - 120:
            x, y = 15, y + 22

    # ---- right top: rotating 3D model with corresponded parts / points highlighted
    X0, Y0, RW, RH = 690, 50, W - 700, 360
    put(img, "Correspondence on the CAD model (rotating)", (X0, Y0 + 5), 0.55, (60, 60, 60))
    R = view_rotation(v.az + 40.0 * t, 20.0)
    polys = model.polylines(view_direction(R))
    proj = [(project(p, R), k) for p, k in polys]
    allp = np.vstack([p for p, _ in proj])
    lo, hi = allp.min(0), allp.max(0)
    sc = 0.85 * min(RW, RH - 20) / max(float((hi - lo).max()), 1e-9)
    mid = (lo + hi) / 2
    rcx, rcy = X0 + RW / 2, Y0 + 15 + (RH - 20) / 2

    def rpx(q):
        return _to_px((q - mid) * sc, rcx, rcy, 1.0)

    hit = {parts.index(r["part"]) for r in res.parts if r["share"] > 0.02}
    for p, k in proj:
        cv2.polylines(img, [rpx(p).reshape(-1, 1, 2)], False, (200, 200, 200), 1, cv2.LINE_AA)
    for p, k in proj:
        if k in hit:
            cv2.polylines(img, [rpx(p).reshape(-1, 1, 2)], False, part_colour(k), 2, cv2.LINE_AA)
    on = res.dist < res.tau
    for q, k in zip(rpx(project(res.point_3d[on], R)), res.point_part[on]):
        cv2.circle(img, tuple(q), 3, part_colour(k), -1, cv2.LINE_AA)

    # ---- right bottom: ranking and metrics
    y0 = Y0 + RH + 20
    put(img, "Ranking", (X0, y0), 0.6, (20, 20, 20), 2)
    for i, r in enumerate(res.ranking[:5]):
        yy = y0 + 14 + 24 * i
        cv2.rectangle(img, (X0 + 110, yy), (X0 + 110 + int(220 * r["prob"]), yy + 16),
                      (90, 160, 60) if i == 0 else (180, 180, 180), -1)
        put(img, f"{r['model']}", (X0, yy + 13), 0.5)
        put(img, f"{r['prob']:.2f}  (score {r['score']:.3f})", (X0 + 340, yy + 13), 0.45, (80, 80, 80))
    m = res.metrics
    lines = [f"precision@tau {m['precision_at_tau']:.2f}   recall@tau {m['recall_at_tau']:.2f}   F {m['f_score']:.2f}",
             f"chamfer sketch->model {m['chamfer_sketch_to_model']:.3f}   model->sketch {m['chamfer_model_to_sketch']:.3f}",
             f"aspect-ratio error{' (3D)' if is3d else ''} {m.get('aspect_ratio_error', m.get('aspect_ratio_error_3d', 0)):.2f}"
             f"   margin to 2nd {m['match_margin']:.3f}   (tau={res.tau})"]
    if is3d:
        lines.append(f"ICP: rotation {m['icp_rotation_deg']:.0f} deg from the start view, scale x{m['icp_scale']:.2f}"
                     "   (distances in 3D, gesture width = 1)")
    for i, line in enumerate(lines):
        put(img, line, (X0, y0 + 150 + 22 * i), 0.45, (50, 50, 50))
    return img


# --------------------------------------------------------------------------- 2 x 2 screen layout
GRID_TITLES = ["1  Webcam - gesture capture", "2  Sketch strokes", "3  3D sketch (drag to rotate)",
               "4  CAD match - correspondence"]


def fit(img, size, bg=(30, 30, 30)):
    """Resize img into size (W, H), keeping its aspect ratio (letterbox)."""
    W, H = size
    if img is None:
        return np.full((H, W, 3), bg, np.uint8)
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.full((H, W, 3), bg, np.uint8)
    x0, y0 = (W - nw) // 2, (H - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


def placeholder(size, lines, bg=(245, 245, 245)):
    W, H = size
    img = np.full((H, W, 3), bg, np.uint8)
    for i, line in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(line, FONT, 0.7, 2)
        put(img, line, ((W - tw) // 2, H // 2 - 20 * len(lines) + 40 * i), 0.7, (120, 120, 120), 2)
    return img


def cell_view_size(screen, bar=28):
    """Size (W, H) available to each view inside a cell (cell minus its title bar)."""
    W, H = screen
    return W // 2, H // 2 - bar


def compose_grid(views, screen, titles=GRID_TITLES, bar=28, active=None):
    """Four views -> one screen image, 2 x 2 equal cells [0 1; 2 3], each with a title bar."""
    W, H = screen
    cw, ch = W // 2, H // 2
    out = np.full((H, W, 3), 20, np.uint8)
    for k, v in enumerate(views):
        r, c = divmod(k, 2)
        cell = np.full((ch, cw, 3), 35, np.uint8)
        cell[bar:] = fit(v, (cw, ch - bar))
        put(cell, titles[k], (12, bar - 9), 0.6, (0, 220, 255) if active == k else (235, 235, 235), 1)
        cv2.rectangle(cell, (0, 0), (cw - 1, ch - 1), (90, 90, 90), 1)
        out[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = cell
    return out
