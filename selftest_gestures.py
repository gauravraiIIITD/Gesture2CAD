#!/usr/bin/env python3
"""
selftest_gestures.py
Checks the gesture rules without a webcam: builds synthetic hands (21 landmarks,
metric and image) in each pose, checks the pose classifier, then plays a scripted
session through GestureEditor (draw, pen up, erase, reshape, move, detail,
resize, undo, match) and checks the outcome. Saves preview images to selftest/.

    python selftest_gestures.py
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from gesture_rules import GestureEditor, RULES, classify_pose
from hand_profile import HandObs, profile_from_landmarks
import viz

IMG_W, IMG_H, HFOV = 1280, 720, 60.0
F = 0.5 * IMG_W / math.tan(math.radians(HFOV) / 2)
CANVAS = (1400, 700)
RX = 0.84
RY = RX * (IMG_W / IMG_H) * (CANVAS[1] / CANVAS[0])


def to_canvas(q):
    q = np.asarray(q, float)[:, :2]
    return np.stack([(q[:, 0] - 0.5) / RX * CANVAS[0] + CANVAS[0] / 2,
                     (q[:, 1] - 0.5) / RY * CANVAS[1] + CANVAS[1] / 2], 1)


def from_canvas(p):
    return np.array([(p[0] - CANVAS[0] / 2) / CANVAS[0] * RX + 0.5, (p[1] - CANVAS[1] / 2) / CANVAS[1] * RY + 0.5])


# ----------------------------------------------------------------------------- synthetic hand (metres)
MCP = {"index": (-0.03, -0.09), "middle": (-0.01, -0.092), "ring": (0.01, -0.088), "pinky": (0.028, -0.08)}
BASE = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def _finger(name, state):
    x, y = MCP[name]
    m = np.array([x, y, 0.0])
    if state == "ext":
        return [m, m + [0, -0.045, 0], m + [0, -0.07, 0], m + [0, -0.092, 0]]
    if state == "curl":                       # fingertip folded into the palm
        return [m, m + [0, -0.03, -0.03], m + [0, -0.005, -0.045], m + [0, 0.02, -0.035]]
    if state == "pinch":                       # bent towards the thumb tip
        return [m, m + [-0.005, -0.04, -0.015], m + [-0.015, -0.055, -0.035], np.array([-0.055, -0.145, -0.05])]
    if state == "grab":
        return [m, m + [-0.005, -0.043, -0.015], m + [-0.02, -0.058, -0.035], np.array([-0.05, -0.147, -0.05])]


def make_world(pose):
    fingers = dict(index="curl", middle="curl", ring="curl", pinky="curl")
    thumb = [(-0.035, -0.03, -0.01), (-0.05, -0.05, -0.025), (-0.04, -0.07, -0.045), (-0.02, -0.075, -0.05)]
    if pose in ("POINT", "VEE", "THREE", "OPEN"):
        n = {"POINT": 1, "VEE": 2, "THREE": 3, "OPEN": 4}[pose]
        for f in list(fingers)[:n]:
            fingers[f] = "ext"
        if pose == "OPEN":
            thumb = [(-0.035, -0.03, -0.01), (-0.055, -0.05, -0.02), (-0.075, -0.07, -0.02), (-0.09, -0.09, -0.02)]
    elif pose in ("PINCH", "GRAB"):
        fingers["index"] = "pinch"
        if pose == "GRAB":
            fingers["middle"] = "grab"
        thumb = [(-0.035, -0.03, -0.01), (-0.055, -0.05, -0.02), (-0.065, -0.1, -0.04), (-0.057, -0.141, -0.05)]
    elif pose == "THUMBS_UP":
        thumb = [(-0.035, -0.03, -0.01), (-0.05, -0.06, -0.02), (-0.055, -0.1, -0.02), (-0.06, -0.14, -0.02)]
    P = np.zeros((21, 3))
    P[1:5] = np.array(thumb)
    for f, st in fingers.items():
        P[BASE[f]:BASE[f] + 4] = _finger(f, st)
    return P


def make_hand(key, pose, target_canvas, ids=(8,), depth=0.5):
    """A HandObs in `pose` whose landmarks `ids` (mean) project to `target_canvas`."""
    world = make_world(pose)
    q = from_canvas(np.asarray(target_canvas, float))
    u, v = q[0] * IMG_W, q[1] * IMG_H
    want = np.array([(u - IMG_W / 2) * depth / F, (v - IMG_H / 2) * depth / F, depth])
    cam = world - world[list(ids)].mean(0) + want
    img = np.c_[cam[:, 0] / cam[:, 2] * F / IMG_W + 0.5, cam[:, 1] / cam[:, 2] * F / IMG_H + 0.5, cam[:, 2] - cam[0, 2]]
    pinch = float(np.linalg.norm(world[4] - world[8]) / np.linalg.norm(world[9] - world[0]))
    return HandObs(key, 0.99, profile_from_landmarks(img), img, pinch, profile_from_landmarks(cam), cam,
                   world - world.mean(0), IMG_W / IMG_H)


# ----------------------------------------------------------------------------- scripted session
class Session:
    def __init__(self):
        self.ed = GestureEditor(to_canvas)
        self.t = 0.0
        self.events = []

    def run(self, frames, hands_fn):
        for i in range(frames):
            self.t += 1 / 30
            self.events += self.ed.update(hands_fn(i), self.t)

    def pose(self, key, pose, path, frames=20, ids=(8,)):
        path = np.asarray(path, float)
        self.run(frames, lambda i: [make_hand(key, pose, path[min(i, len(path) - 1)], ids)])

    def hold(self, key, pose, at, seconds, ids=(8,)):
        self.run(int(seconds * 30), lambda i: [make_hand(key, pose, at, ids)])


def line(a, b, n):
    return np.linspace(a, b, n)


def main():
    out = Path("selftest")
    out.mkdir(exist_ok=True)
    ok = True

    print("Pose classifier:")
    for pose in ("POINT", "VEE", "THREE", "OPEN", "FIST", "THUMBS_UP", "PINCH", "GRAB"):
        got = classify_pose(make_hand("Right", pose, (700, 350)))[0]
        print(f"  {pose:<10} -> {got}")
        ok &= got == pose

    S = Session()
    ed = S.ed

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")

    print("Rules:")
    # 1 draw + 2 stop
    S.pose("Right", "OPEN", [(300, 200)], 6)
    S.pose("Right", "POINT", line((300, 200), (700, 200), 40), 40)
    S.pose("Right", "OPEN", [(700, 200)], 8)
    check("1 draw (POINT) + 2 stop (OPEN) -> one stroke", len(ed.strokes) == 1)
    S.pose("Right", "POINT", [(300 + 120 * math.cos(a), 450 + 120 * math.sin(a)) for a in np.linspace(0, 6.2, 60)], 60)
    S.pose("Right", "OPEN", [(420, 450)], 8)
    S.pose("Right", "POINT", line((900, 150), (1200, 550), 40), 40)
    S.pose("Right", "OPEN", [(1200, 550)], 8)
    check("three strokes drawn", len(ed.strokes) == 3)
    first, circle, diag = ed.strokes
    # 3 erase the diagonal with V
    S.hold("Right", "VEE", (1050, 350), 0.8, ids=(8, 12))
    check("3 erase stroke (V held 0.5 s)", diag not in ed.strokes and len(ed.strokes) == 2)
    # 4 reshape the line by pinching its middle and pulling down
    before = np.array(first["points"]).copy()
    S.pose("Right", "OPEN", [(500, 260)], 6)
    S.pose("Right", "PINCH", list(line((500, 202), (500, 202), 12)) + list(line((500, 202), (500, 290), 25)), 37, ids=(4, 8))
    S.pose("Right", "OPEN", [(500, 290)], 6)
    after = np.array(first["points"])
    mid = np.argmin(np.abs(before[:, 0] - 500))
    check(f"4 reshape (PINCH drag): middle moved {after[mid, 1] - before[mid, 1]:.0f}px, ends {abs(after[0, 1] - before[0, 1]):.0f}px",
          after[mid, 1] - before[mid, 1] > 60 and abs(after[0, 1] - before[0, 1]) < 15)
    # 4 move the circle with GRAB
    c0 = np.array(circle["points"]).mean(0)
    S.pose("Right", "GRAB", list(line((420, 450), (420, 450), 12)) + list(line((420, 450), (520, 420), 25)), 37, ids=(4, 8, 12))
    S.pose("Right", "OPEN", [(520, 420)], 6)
    c1 = np.array(circle["points"]).mean(0)
    check(f"4 move stroke (GRAB drag): shift {c1 - c0}", np.allclose(c1 - c0, [100, -30], atol=8))
    # 5 detail mode: toggle, draw a small mark, toggle off
    S.hold("Right", "THREE", (800, 600), 1.0, ids=(12,))
    check("5 detail mode toggled on (THREE held)", ed.detail)
    S.pose("Right", "OPEN", [(700, 450)], 6)
    S.pose("Right", "POINT", line((522, 420), (622, 420), 30), 30)   # starts near the circle -> snaps to it
    S.pose("Right", "OPEN", [(622, 420)], 6)
    det = ed.strokes[-1]
    P = np.array(det["points"])
    check(f"5 detail stroke: length {np.linalg.norm(P[-1] - P[0]):.0f}px for 100px hand motion, flagged detail",
          det.get("detail") and np.linalg.norm(P[-1] - P[0]) < 45)
    S.hold("Right", "THREE", (800, 600), 1.0, ids=(12,))
    check("5 detail mode toggled off", not ed.detail)
    # 6 resize everything with two-hand pinch
    bbox0 = np.ptp(np.vstack([s["points"] for s in ed.strokes]), axis=0)
    S.run(10, lambda i: [make_hand("Right", "OPEN", (900, 350)), make_hand("Left", "OPEN", (300, 350))])
    S.run(40, lambda i: [make_hand("Right", "PINCH", (800 + 5 * max(0, i - 12), 350), (4, 8)),
                         make_hand("Left", "PINCH", (400 - 5 * max(0, i - 12), 350), (4, 8))])
    preview = viz.draw_editor(CANVAS, ed)
    cam = viz.draw_webcam_hud(np.full((IMG_H, IMG_W, 3), 70, np.uint8),
                              [make_hand("Right", "PINCH", (940, 350), (4, 8)), make_hand("Left", "PINCH", (260, 350), (4, 8))],
                              ed, (0.08, 0.13, 0.92, 0.87), ["control: gesture"], RULES)
    S.run(8, lambda i: [make_hand("Right", "OPEN", (950, 350)), make_hand("Left", "OPEN", (250, 350))])
    bbox1 = np.ptp(np.vstack([s["points"] for s in ed.strokes]), axis=0)
    check(f"6 resize sketch (two-hand PINCH): x{bbox1[0] / bbox0[0]:.2f}", bbox1[0] / bbox0[0] > 1.4)
    cv2.imwrite(str(out / "resize_canvas.png"), preview)
    cv2.imwrite(str(out / "resize_webcam_hud.png"), cam)
    # 6 resize one stroke: grab the circle with the right hand, pinch with the left, spread
    circ0 = np.ptp(np.array(circle["points"]), axis=0)
    cpos = np.array(circle["points"])[np.array(circle["points"])[:, 0].argmax()]
    S.run(45, lambda i: [make_hand("Right", "GRAB", cpos, (4, 8, 12)),
                         make_hand("Left", "OPEN" if i < 15 else "PINCH", (cpos[0] - 200 - 4 * max(0, i - 25), cpos[1]), (4, 8))])
    S.run(8, lambda i: [make_hand("Right", "OPEN", cpos), make_hand("Left", "OPEN", (cpos[0] - 300, cpos[1]))])
    circ1 = np.ptp(np.array(circle["points"]), axis=0)
    check(f"6 resize one stroke (GRAB + PINCH): x{circ1[0] / circ0[0]:.2f}", circ1[0] / circ0[0] > 1.2)
    # 3 undo with a fist, then 2 finish with thumbs-up
    n = len(ed.strokes)
    S.hold("Right", "FIST", (700, 350), 0.9, ids=(0, 9))
    check("3 undo (FIST 0.6 s) removed the last stroke", len(ed.strokes) == n - 1)
    S.pose("Right", "OPEN", [(700, 350)], 6)
    S.hold("Right", "THUMBS_UP", (700, 350), 1.3, ids=(4,))
    check("2 finish + match (THUMBS-UP 1 s) -> 'match' event", S.events.count("match") == 1)
    cv2.imwrite(str(out / "final_canvas.png"), viz.draw_editor(CANVAS, ed))
    # clear with a long fist
    S.pose("Right", "OPEN", [(700, 350)], 6)
    S.hold("Right", "FIST", (700, 350), 2.3, ids=(0, 9))
    check("3 clear all (FIST 2 s)", len(ed.strokes) == 0)

    print("\nALL RULES OK" if ok else "\nSOME CHECKS FAILED")
    print(f"Preview images in {out}/")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
