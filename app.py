#!/usr/bin/env python3
"""
Gesture -> sketch -> CAD correspondence.

  python app.py                       live webcam, hand-gesture control
  python app.py --control space       live; SPACE toggles the pen instead of gestures
  python app.py --load sessions/sketch_XXXX.json      re-match a saved gesture
  python app.py --demo chair          synthetic sketch, no webcam ('N' = new one)
  python app.py --eval 10             synthetic accuracy check (prints only)
  python app.py --export-models cad_out               STEP + JSON construction sequences

Hand-gesture control (default): see GESTURE_RULES.md; the rules are also shown on the webcam window.
Keys (fallback): SPACE pen (--control space) | U undo | C clear | D detail mode | M match | S save |
                 H rules panel | F full screen on/off | R auto-rotate 3D | 0 reset 3D | Q/Esc quit
Screen: one full-screen window split into 4 equal views:
        [1 webcam + gesture HUD | 2 sketch strokes]
        [3 3D sketch (drag)     | 4 CAD match / correspondence]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from matcher import ViewBank, evaluate, synthetic_sketch
import viz

DRAW_POINTS = {"tip": 0, "joint": 1, "knuckle": 2, "palm": 3}


# --------------------------------------------------------------------------- models
def load_models(backend):
    if backend in ("brep", "auto"):
        try:
            from cad_brep import build_brep_models
            return build_brep_models(), "brep"
        except ImportError as e:
            if backend == "brep":
                sys.exit(f"B-rep backend needs CadQuery ({e}). Install it: pip install cadquery")
            print(f"CadQuery not available ({e}); using the primitive models.")
    from cad_models import build_models
    return build_models(), "primitive"


def export_models(folder, backend):
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    models, used = load_models(backend)
    if used == "brep":
        from cad_brep import export_sequence, export_step
        for m in models:
            export_step(m, out / f"{m.name}.step")
            export_sequence(m, out / f"{m.name}.json")
        print(f"Wrote {len(models)} STEP assemblies + JSON construction sequences to {out}/")
    else:
        from cad_models import export_obj
        for m in models:
            export_obj(m, out / f"{m.name}.obj")
        print(f"Wrote {len(models)} OBJ files to {out}/ (install CadQuery for STEP)")


# --------------------------------------------------------------------------- reporting / io
def print_result(res):
    print("\n=== Ranking (lower score = closer) ===")
    for i, r in enumerate(res.ranking[:5]):
        print(f"  {i + 1}. {r['model']:<10} score={r['score']:.4f}  p={r['prob']:.2f}  "
              f"view az={r['az']:.0f} el={r['el']:.0f}")
    print("=== Gesture-quality metrics (best match) ===")
    for k, val in res.metrics.items():
        print(f"  {k:<26} {val:.3f}")
    print("=== Stroke -> part correspondence ===")
    for s in res.strokes:
        print(f"  stroke {s['stroke']:>2}: {s['part']:<12} {100 * s['share']:5.1f}% of its points | "
              f"{100 * s['on_model']:5.1f}% within tau | mean dist {s['mean_dist']:.3f}")
    print("  parts touched :", ", ".join(f"{r['part']} ({100 * r['share']:.0f}%)" for r in res.parts))
    print("  parts missing :", ", ".join(res.missing_parts) or "-")


def save_session(outdir: Path, strokes, size, images: dict, result=None):
    strokes = [{k: v for k, v in s.items() if not k.startswith("_")} if isinstance(s, dict) else s
               for s in strokes]
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    data = {"canvas": list(size), "units3d": "m, camera frame (X right, Y down, Z away)", "strokes": []}
    for st in strokes:
        if isinstance(st, dict):
            data["strokes"].append({k: (v if k in ("hand", "detail") else np.asarray(v).tolist())
                                    for k, v in st.items()})
        else:
            data["strokes"].append({"hand": "synthetic", "points": np.asarray(st).tolist()})
    if result is not None:
        data["match"] = {"ranking": result.ranking, "metrics": result.metrics, "strokes": result.strokes,
                         "parts": result.parts, "missing_parts": result.missing_parts}
    (outdir / f"sketch_{stamp}.json").write_text(json.dumps(data))
    for name, img in images.items():
        if img is not None:
            cv2.imwrite(str(outdir / f"{name}_{stamp}.png"), img)
    print(f"Saved session to {outdir}/ (*_{stamp}.*)")


def load_session(path):
    data = json.loads(Path(path).read_text())
    strokes = [{k: (v if k in ("hand", "detail") else np.asarray(v, float)) for k, v in s.items()}
               for s in data["strokes"]]
    return strokes, tuple(data.get("canvas", (1400, 700)))


def _points(strokes):
    return [s["points"] if isinstance(s, dict) else s for s in strokes]


# --------------------------------------------------------------------------- screen
WIN = "Gesture2Sketch2CAD"


def screen_size(arg):
    """Screen resolution: 'auto' asks the window system (tkinter), else 'WxH'."""
    if arg and arg != "auto":
        w, h = (int(v) for v in arg.lower().split("x"))
        return w - w % 2, h - h % 2
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        if w > 2.5 * h:                      # several monitors side by side: use one of them
            w = int(h * 16 / 9)
        return w - w % 2, h - h % 2
    except Exception:
        return 1920, 1080


def open_screen(screen, windowed):
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    if windowed:
        cv2.resizeWindow(WIN, *screen)
    else:
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cw, ch = screen[0] // 2, screen[1] // 2
    # the 3D view is the bottom-left cell: mouse drags there rotate it
    return viz.OrbitControl(WIN, region=(0, ch, cw, 2 * ch))


def toggle_fullscreen():
    full = cv2.getWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)


def result_view(result, t):
    if result is None:
        return viz.placeholder((1280, 720), ["No CAD match yet", "thumbs-up 1 s (or key M) to match"])
    return viz.render_result(result, t)


# --------------------------------------------------------------------------- viewer (demo/load)
def run_viewer(bank, strokes, size, title, regen=None, headless=False, outdir=Path("sessions"),
               screen=(1920, 1080), windowed=False):
    res = bank.match(_points(strokes))
    print(f"\n[{title}]")
    print_result(res)
    vsize = viz.cell_view_size(screen)
    cam_ph = viz.placeholder(vsize, ["No webcam in this mode", title])
    t0 = last = time.time()

    def frame(orbit_az=25.0, orbit_el=15.0, t=0.6):
        sk = viz.draw_sketch(size, strokes, message=title)
        v3 = viz.draw_sketch3d(strokes, az=orbit_az, el=orbit_el, size=vsize,
                               message="" if any(isinstance(s, dict) and len(s.get("points3d", [])) for s in strokes)
                               else "this sketch has no 3D data")
        return viz.compose_grid([cam_ph, sk, v3, viz.render_result(res, t)], screen), sk, v3

    if headless:
        img, sk, v3 = frame()
        save_session(outdir, strokes, size, {"screen": img, "sketch": sk, "match": viz.render_result(res, 0.6)}, res)
        return
    orbit = open_screen(screen, windowed)
    while True:
        now = time.time()
        orbit.step(now - last)
        last = now
        img, sk, v3 = frame(orbit.az, orbit.el, now - t0)
        cv2.imshow(WIN, img)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("f"):
            toggle_fullscreen()
        if key == ord("r"):
            orbit.auto = not orbit.auto
        if key == ord("0"):
            orbit.reset()
        if key == ord("s"):
            save_session(outdir, strokes, size, {"screen": img, "sketch": sk}, res)
        if key == ord("n") and regen is not None:
            strokes, title = regen()
            res = bank.match(_points(strokes))
            cam_ph = viz.placeholder(vsize, ["No webcam in this mode", title])
            print(f"\n[{title}]")
            print_result(res)
            t0 = time.time()
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------- live
def run_live(bank, args):
    from hand_profile import HandTracker
    from gesture_rules import RULES, GestureEditor

    tracker = HandTracker(max_hands=args.hands, joint=args.joint, hfov_deg=args.fov)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Camera returned no frame")
    fh, fw = frame.shape[:2]
    screen = screen_size(args.screen)
    vsize = viz.cell_view_size(screen)
    W, H = vsize if args.canvas == "auto" else (int(v) for v in args.canvas.lower().split("x"))
    size = (W, H)

    # drawing area: the central part of the frame, mapped to the canvas without distortion
    rx = 1.0 - 2.0 * args.margin
    ry = rx * (fw / fh) * (H / W)
    area = (0.5 - rx / 2, 0.5 - ry / 2, 0.5 + rx / 2, 0.5 + ry / 2)

    def to_canvas(q):
        q = np.asarray(q, float)[:, :2]
        return np.stack([(q[:, 0] - 0.5) / rx * W + W / 2, (q[:, 1] - 0.5) / ry * H + H / 2], 1)

    editor = GestureEditor(to_canvas)
    draw_idx = DRAW_POINTS[args.draw_point]
    orbit = open_screen(screen, args.windowed)

    pen_on, show_rules, result, t_res, msg = False, True, None, 0.0, ""
    t0, last_ms, last_t = time.time(), -1, time.time()

    def do_match():
        nonlocal result, t_res, msg
        editor.finish_all()
        if not editor.strokes:
            msg = "nothing to match yet"
            return
        result = bank.match(_points(editor.strokes))
        t_res = time.time()
        msg = f"best: {result.ranking[0]['model']} (p={result.ranking[0]['prob']:.2f})"
        print_result(result)

    print(f"Hand tracking: {tracker.backend}. Control: {args.control}. Camera {fw}x{fh}. "
          f"Screen {screen[0]}x{screen[1]} (4 views of {vsize[0]}x{vsize[1]}), canvas {W}x{H}.")
    n_strokes = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not args.no_mirror:
            frame = cv2.flip(frame, 1)
        now = time.time()
        now_ms = max(int((now - t0) * 1000), last_ms + 1)
        last_ms = now_ms
        hands = tracker.process(frame, now_ms)

        events = editor.update(hands, now, args.control, pen_on, draw_idx)
        if "match" in events or (args.auto and len(editor.strokes) > n_strokes):
            do_match()
        n_strokes = len(editor.strokes)

        status = [f"control: {args.control}{' (pen ' + ('ON' if pen_on else 'off') + ')' if args.control == 'space' else ''}"
                  f"   hands: {len(hands)}   strokes: {len(editor.strokes)}   H rules  F fullscreen  Q quit"]
        cam_img = viz.draw_webcam_hud(frame, hands, editor, area, status,
                                      RULES if (show_rules and args.control == "gesture") else None)
        sk_img = viz.draw_editor(size, editor, msg)
        orbit.step(now - last_t)
        last_t = now
        img3d = viz.draw_sketch3d(editor.strokes, editor.active, hands, orbit.az, orbit.el, size=vsize)
        res_img = result_view(result, now - t_res)
        active = 3 if result is not None and now - t_res < 1.5 else None
        screen_img = viz.compose_grid([cam_img, sk_img, img3d, res_img], screen, active=active)
        cv2.imshow(WIN, screen_img)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            pen_on = not pen_on
        elif key == ord("c"):
            editor.clear()
            result = None
        elif key == ord("u"):
            editor.undo()
        elif key == ord("d"):
            editor.toggle_detail()
        elif key == ord("h"):
            show_rules = not show_rules
        elif key == ord("f"):
            toggle_fullscreen()
        elif key == ord("m"):
            do_match()
        elif key == ord("r"):
            orbit.auto = not orbit.auto
        elif key == ord("0"):
            orbit.reset()
        elif key == ord("s"):
            save_session(Path(args.out), editor.strokes, size,
                         {"screen": screen_img, "sketch": sk_img, "sketch3d": img3d, "webcam": cam_img,
                          "match": res_img if result is not None else None}, result)
    cap.release()
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["auto", "brep", "primitive"], default="auto",
                    help="brep: CadQuery B-rep CAD models (default when installed); primitive: no CadQuery")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--control", choices=["gesture", "space", "pinch"], default="gesture",
                    help="gesture: hand-gesture rules (GESTURE_RULES.md); space: SPACE toggles the pen; "
                         "pinch: draw while thumb and index touch")
    ap.add_argument("--draw-point", choices=list(DRAW_POINTS), default="tip",
                    help="profile point that draws in space/pinch control (gesture control draws with the index tip)")
    ap.add_argument("--screen", default="auto", help="screen size WxH for the 2x2 layout (auto = detect)")
    ap.add_argument("--windowed", action="store_true", help="start in a normal window instead of full screen")
    ap.add_argument("--joint", choices=["pip", "dip"], default="pip",
                    help="middle-finger joint used as profile point 2")
    ap.add_argument("--hands", type=int, default=2)
    ap.add_argument("--canvas", default="auto", help="sketch canvas size WxH (auto = size of a screen quarter)")
    ap.add_argument("--margin", type=float, default=0.08,
                    help="frame margin left/right that is not used for drawing (smaller arm movements)")
    ap.add_argument("--fov", type=float, default=60.0, help="webcam horizontal field of view, degrees (3D depth)")
    ap.add_argument("--auto", action="store_true", help="re-match whenever a stroke is added")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--out", default="sessions")
    ap.add_argument("--load", help="saved sketch JSON to match")
    ap.add_argument("--demo", help="synthetic sketch of one model name, or 'random'")
    ap.add_argument("--eval", type=int, help="synthetic sketches per model for an accuracy check")
    ap.add_argument("--export-models", help="folder for the CAD models (STEP + JSON, or OBJ without CadQuery)")
    ap.add_argument("--headless", action="store_true", help="with --demo/--load: print and save, no windows")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.export_models:
        export_models(args.export_models, args.backend)
        return

    t = time.time()
    models, used = load_models(args.backend)
    bank = ViewBank(models)
    print(f"CAD backend: {used}. View bank: {len(bank.models)} models x "
          f"{len(next(iter(bank.views.values())))} views ({time.time() - t:.1f}s)")
    names = list(bank.models)

    if args.eval:
        r = evaluate(bank, args.eval, args.seed)
        print(f"\nSynthetic sketches: top-1 {r['top1']:.2%}, top-3 {r['top3']:.2%}")
        w = max(len(n) for n in r["names"])
        print(" " * (w + 2) + " ".join(n[:4].rjust(4) for n in r["names"]))
        for n, row in zip(r["names"], r["confusion"]):
            print(n.rjust(w) + "  " + " ".join(f"{v:4d}" for v in row))
    elif args.load:
        strokes, size = load_session(args.load)
        run_viewer(bank, strokes, size, Path(args.load).name, headless=args.headless, outdir=Path(args.out),
                   screen=screen_size(args.screen), windowed=args.windowed)
    elif args.demo:
        if args.demo != "random" and args.demo not in names:
            sys.exit(f"--demo must be one of {names} or 'random'")
        rng = np.random.default_rng(args.seed)
        screen = screen_size(args.screen)
        W, H = viz.cell_view_size(screen) if args.canvas == "auto" else (int(v) for v in args.canvas.lower().split("x"))

        def regen():
            name = rng.choice(names) if args.demo == "random" else args.demo
            strokes, (az, el) = synthetic_sketch(bank.models[name], rng, (W, H))
            return strokes, f"synthetic {name} (az={az:.0f}, el={el:.0f})  -  N: new sketch"

        strokes, title = regen()
        run_viewer(bank, strokes, (W, H), title, regen, args.headless, Path(args.out), screen, args.windowed)
    else:
        run_live(bank, args)


if __name__ == "__main__":
    main()
