"""
matcher3d.py
3D gesture strokes -> CAD model 3D edges, with the same score as the 2D matcher:

    score = mean min(d(strokes -> CAD edges), 0.2) + 0.5 * mean min(d(CAD outline -> strokes), 0.2)

Distances are 3D, in units where the gesture's extent in the image plane is 1.
  CAD edges   = the B-rep edges of every part, plus the silhouette lines of curved faces
                for the viewing direction (dense points, each tied to its part).
  CAD outline = the CAD edge points that lie on the model's outline as seen from the
                camera: a 3D version of the 2D outline, so hidden and inner edges again
                count only in precision.

Alignment: a similarity transform (rotation, scale, translation) between the strokes and the
CAD model. It starts from the best 2D views of each model (the strokes' orthographic
projection scored against the view bank, as in matcher.py) and is refined by weighted 3D ICP
on the same precision and coverage pairs, with the rotation kept within +/-30 degrees and
the scale within 0.75-1.33 of the start.

Inputs are the strokes' `points3d`: metres in the camera frame (X right, Y down, Z away).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from cad_models import project, view_direction, view_rotation
from matcher import SPACING, TRUNC, ViewBank, bbox_frame, render_view, resample_polyline


def cam_to_view(P):
    """Camera frame (X right, Y down, Z away) -> view frame (x right, y up, z towards the viewer)."""
    return np.asarray(P, dtype=float).reshape(-1, 3) * [1.0, -1.0, -1.0]


view_to_cam = cam_to_view          # the same flip both ways


def _score(dp, dc, lam):
    return float(np.minimum(dp, TRUNC).mean() + lam * np.minimum(dc, TRUNC).mean())


def principal_extents(P):
    """Sorted extents along the principal axes (rotation invariant)."""
    X = P - P.mean(0)
    ev = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1]
    return np.sqrt(np.maximum(ev, 1e-12))


# ----------------------------------------------------------------------------- data
@dataclass
class Sketch3D:
    points: np.ndarray       # (P,3) resampled, normalised view frame
    stroke_ids: np.ndarray
    strokes: list            # normalised strokes
    centre: np.ndarray       # view-frame metres
    scale: float             # metres per normalised unit

    @property
    def n_strokes(self):
        return len(self.strokes)


@dataclass
class View3D:
    view: object             # matcher.ViewData
    R: np.ndarray            # model -> view rotation
    centre: np.ndarray       # 3D normalisation of the model in this view
    scale: float
    edges: np.ndarray        # (N,3) normalised CAD edge points
    outline: np.ndarray      # (K,3) the CAD edge points on the outline
    tree: cKDTree = field(repr=False, default=None)

    def model_to_norm(self, P):
        return (np.asarray(P, float) @ self.R.T - self.centre) / self.scale


@dataclass
class Candidate3D:
    model: str
    v3: View3D
    score: float
    aligned: np.ndarray      # stroke points after ICP, in the view's normalised frame
    transform: tuple         # (s, R, t): aligned = s * R @ p + t


@dataclass
class Match3DResult:
    sketch: Sketch3D
    ranking: list
    best: Candidate3D
    model: object
    dist: np.ndarray
    point_part: np.ndarray
    point_norm: np.ndarray   # matched CAD edge point, normalised frame
    point_3d: np.ndarray     # matched CAD edge point, model coordinates (metres)
    outline_dist: np.ndarray
    strokes: list
    parts: list
    missing_parts: list
    metrics: dict
    tau: float
    is3d: bool = True

    def model_to_camera(self, P):
        """CAD model coordinates (metres) -> the strokes' camera frame (metres)."""
        s, R, t = self.best.transform
        E = self.best.v3.model_to_norm(P)
        D = (E - t) @ R / s                       # inverse of aligned = s R D + t
        return view_to_cam(D * self.sketch.scale + self.sketch.centre)

    def overlay_camera(self):
        """The fitted CAD model's edges in the strokes' camera frame, as polylines with part index."""
        v = self.best.v3
        return [(self.model_to_camera(p), k) for p, k in self.model.polylines(view_direction(v.R))]


# ----------------------------------------------------------------------------- helpers
def prepare_strokes3d(strokes_cam, min_points=2):
    strokes = [cam_to_view(s) for s in strokes_cam if s is not None and len(s) >= min_points]
    if not strokes:
        return None
    allp = np.vstack(strokes)
    c2, scale = bbox_frame(allp[:, :2])           # image-plane extent: depth noise does not set the scale
    centre = np.array([c2[0], c2[1], allp[:, 2].mean()])
    norm = [(s - centre) / scale for s in strokes]
    pts, ids = [], []
    for i, s in enumerate(norm):
        r = resample_polyline(s, SPACING)
        pts.append(r)
        ids.append(np.full(len(r), i))
    return Sketch3D(np.vstack(pts), np.concatenate(ids), norm, centre, scale)


def _sim3(src, dst, w):
    w = w / w.sum()
    ms, md = w @ src, w @ dst
    X, Y = src - ms, dst - md
    cov = (Y * w[:, None]).T @ X
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    var = float((w * (X ** 2).sum(1)).sum())
    s = float(np.trace(np.diag(S) @ D) / var) if var > 1e-12 else 1.0
    return s, R, ms, md


def _clamp_rotation(R, max_deg):
    rv = Rotation.from_matrix(R).as_rotvec()
    ang = np.linalg.norm(rv)
    lim = math.radians(max_deg)
    if ang > lim:
        rv *= lim / ang
    return Rotation.from_rotvec(rv).as_matrix()


def icp3d(sk, v3, lam=0.5, iters=25, max_rot_deg=30.0, scale_range=(0.75, 1.33), trim=0.85,
          max_points=400, seed=0):
    """Weighted similarity ICP moving the strokes onto the CAD edges (precision pairs)
    and the CAD outline onto the strokes (coverage pairs). Runs on a subsample of at most
    max_points stroke and outline points; the caller scores the result on all points."""
    rng = np.random.default_rng(seed)
    full = sk
    if len(sk) > max_points:
        sk = sk[np.sort(rng.choice(len(sk), max_points, replace=False))]
    outline = v3.outline
    if len(outline) > max_points:
        outline = outline[np.sort(rng.choice(len(outline), max_points, replace=False))]
    s, R, t = 1.0, np.eye(3), np.zeros(3)
    cur = sk.copy()
    for _ in range(iters):
        dp, ip = v3.tree.query(cur)
        keep = dp <= np.quantile(dp, trim)
        dc, ic = cKDTree(cur).query(outline)
        keepc = dc <= np.quantile(dc, trim)
        src = np.vstack([sk[keep], sk[ic[keepc]]])
        dst = np.vstack([v3.edges[ip[keep]], outline[keepc]])
        w = np.concatenate([np.full(keep.sum(), 1.0 / max(keep.sum(), 1)),
                            np.full(keepc.sum(), lam / max(keepc.sum(), 1))])
        s, R, ms, md = _sim3(src, dst, w)
        s = float(np.clip(s, *scale_range))
        R = _clamp_rotation(R, max_rot_deg)
        t = md - s * R @ ms
        new = s * sk @ R.T + t
        done = np.abs(new - cur).max() < 5e-4
        cur = new
        if done:
            break
    return s * full @ R.T + t, (s, R, t)


# ----------------------------------------------------------------------------- matcher
class Matcher3D:
    def __init__(self, bank: ViewBank, lam=0.5, top_views=3, tau=0.03, temperature=0.01,
                 max_rot_deg=30.0, scale_range=(0.75, 1.33), outline_tol=0.012, precompute=True):
        self.bank = bank
        self.lam, self.top_views, self.tau, self.temperature = lam, top_views, tau, temperature
        self.max_rot, self.scale_range, self.outline_tol = max_rot_deg, scale_range, outline_tol
        self._cache = {}
        if precompute:                       # build every view's 3D data once, at start-up
            for name, views in bank.views.items():
                for k in range(len(views)):
                    self.view3d(name, k)

    def view3d(self, name, k) -> View3D:
        key = (name, k)
        if key not in self._cache:
            v = self.bank.views[name][k]
            R = view_rotation(v.az, v.el)
            q = v.edge3d @ R.T
            centre = np.array([v.centre[0], v.centre[1], q[:, 2].mean()])
            E = (q - centre) / v.scale
            d, _ = cKDTree(v.sil).query(v.edge2d)
            on = d < self.outline_tol
            outline = E[on] if on.sum() >= 20 else E
            v3 = View3D(v, R, centre, v.scale, E, outline)
            v3.tree = cKDTree(E)
            self._cache[key] = v3
        return self._cache[key]

    def match(self, strokes_cam) -> Match3DResult | None:
        sk = prepare_strokes3d(strokes_cam)
        if sk is None:
            return None
        lam = self.lam
        p2 = sk.points[:, :2]
        tree2 = cKDTree(p2)
        cands = []
        for name, views in self.bank.views.items():
            coarse = []
            for v in views:                     # same coarse 2D pass as matcher.py
                dp, _ = v.tree.query(p2)
                dc, _ = tree2.query(v.sil)
                coarse.append(_score(dp, dc, lam))
            best = None
            for k in np.argsort(coarse)[:self.top_views]:
                v3 = self.view3d(name, int(k))
                aligned, T = icp3d(sk.points, v3, lam, max_rot_deg=self.max_rot, scale_range=self.scale_range)
                dp, _ = v3.tree.query(aligned)
                dc, _ = cKDTree(aligned).query(v3.outline)
                sc = _score(dp, dc, lam)
                if best is None or sc < best.score:
                    best = Candidate3D(name, v3, sc, aligned, T)
            cands.append(best)
        cands.sort(key=lambda c: c.score)
        scores = np.array([c.score for c in cands])
        e = np.exp(-(scores - scores.min()) / self.temperature)
        probs = e / e.sum()
        ranking = []
        for c, p in zip(cands, probs):
            rot = math.degrees(np.linalg.norm(Rotation.from_matrix(c.transform[1]).as_rotvec()))
            ranking.append(dict(model=c.model, score=c.score, prob=float(p), az=c.v3.view.az, el=c.v3.view.el,
                                icp_rot_deg=rot))
        return self._correspondence(sk, cands[0], ranking)

    def _correspondence(self, sk, cand, ranking) -> Match3DResult:
        v3, tau = cand.v3, self.tau
        model = self.bank.models[cand.model]
        parts = model.parts
        dp, ip = v3.tree.query(cand.aligned)
        dc, _ = cKDTree(cand.aligned).query(v3.outline)
        pp = v3.view.edge_part[ip]
        strokes = []
        for i in range(sk.n_strokes):
            m = sk.stroke_ids == i
            if not m.any():
                continue
            counts = np.bincount(pp[m], minlength=len(parts))
            k = int(counts.argmax())
            strokes.append(dict(stroke=i, part=parts[k], share=float(counts[k] / m.sum()),
                                mean_dist=float(dp[m].mean()), on_model=float((dp[m] < tau).mean()),
                                n_points=int(m.sum())))
        part_rows = []
        for k, name in enumerate(parts):
            m = (pp == k) & (dp < tau)
            if m.any():
                part_rows.append(dict(part=name, share=float(m.sum() / len(dp)), n_points=int(m.sum())))
        part_rows.sort(key=lambda r: -r["share"])
        missing = [p for p in parts if p not in {r["part"] for r in part_rows}]
        prec, rec = float((dp < tau).mean()), float((dc < tau).mean())
        eg, es = principal_extents(cand.aligned), principal_extents(v3.edges)
        s, R, _ = cand.transform
        metrics = dict(
            precision_at_tau=prec,
            recall_at_tau=rec,
            f_score=2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0,
            chamfer_sketch_to_model=float(dp.mean()),
            chamfer_model_to_sketch=float(dc.mean()),
            aspect_ratio_error_3d=float(np.mean(np.abs(np.log(eg[1:] / eg[0]) - np.log(es[1:] / es[0])))),
            icp_scale=float(s),
            icp_rotation_deg=float(math.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec()))),
            match_margin=float(ranking[1]["score"] - ranking[0]["score"]) if len(ranking) > 1 else 0.0,
        )
        return Match3DResult(sk, ranking, cand, model, dp, pp, v3.edges[ip], v3.view.edge3d[ip], dc,
                             strokes, part_rows, missing, metrics, tau)


# ----------------------------------------------------------------------------- synthetic 3D gestures
def synthetic_gesture3d(model, rng, canvas=(960, 512), img=(1280, 720), hfov=60.0, margin=0.08,
                        size_m=0.22, dist_m=0.55, depth_squash=(0.5, 1.0), noise_xy=0.006, noise_z=0.015,
                        keep=0.65):
    """A wobbly mid-air 3D gesture of a model, as the webcam pipeline would record it.
    Returns (strokes_px on the canvas, strokes3d in camera metres, (az, el))."""
    az, el = float(rng.uniform(0, 360)), float(rng.uniform(5, 30))
    R = view_rotation(az, el)
    polys = [p for p, _ in model.polylines(view_direction(R))]
    long_enough = [p for p in polys if np.linalg.norm(np.diff(p, axis=0), axis=1).sum() > 0.02 * model.extent()]
    chosen = [p for p in long_enough if rng.random() < keep] or long_enough[:3]
    Q = [p @ R.T for p in chosen]
    allq = np.vstack(Q)
    c = (allq.min(0) + allq.max(0)) / 2
    sc = size_m / float((allq.max(0) - allq.min(0))[:2].max())
    squash = rng.uniform(*depth_squash)                 # people flatten depth in mid-air gestures
    f = 0.5 * img[0] / math.tan(math.radians(hfov) / 2)
    W, H = canvas
    rx = 1 - 2 * margin
    ry = rx * (img[0] / img[1]) * (H / W)
    s2d, s3d = [], []
    for q in Q:
        q = (q - c) * sc
        q[:, 2] *= squash
        r = resample_polyline(q, 0.004)
        n = len(r)
        if n < 3:
            continue
        knots = max(2, n // 12)
        drift = np.stack([np.interp(np.linspace(0, knots - 1, n), np.arange(knots),
                                    rng.normal(0, sd, knots)) for sd in (noise_xy, noise_xy, noise_z)], 1)
        r = r + drift + rng.normal(0, [0.0015, 0.0015, 0.004], (n, 3))
        cam = np.c_[r[:, 0], -r[:, 1], dist_m - r[:, 2]]
        u = cam[:, 0] / cam[:, 2] * f / img[0] + 0.5
        v = cam[:, 1] / cam[:, 2] * f / img[1] + 0.5
        s2d.append(np.stack([(u - 0.5) / rx * W + W / 2, (v - 0.5) / ry * H + H / 2], 1))
        s3d.append(cam)
    return s2d, s3d, (az, el)


def evaluate_2d_vs_3d(bank, matcher3d, n_per_model=5, seed=0, **kw):
    rng = np.random.default_rng(seed)
    names = list(bank.models)
    res = {k: dict(top1=0, top3=0, conf=np.zeros((len(names), len(names)), int)) for k in ("2d", "3d")}
    for i, name in enumerate(names):
        for _ in range(n_per_model):
            s2d, s3d, _ = synthetic_gesture3d(bank.models[name], rng, **kw)
            for key, r in (("2d", bank.match(s2d)), ("3d", matcher3d.match(s3d))):
                order = [x["model"] for x in r.ranking]
                res[key]["conf"][i, names.index(order[0])] += 1
                res[key]["top1"] += order[0] == name
                res[key]["top3"] += name in order[:3]
    total = n_per_model * len(names)
    for key in res:
        res[key]["top1"] /= total
        res[key]["top3"] /= total
    res["names"] = names
    return res
