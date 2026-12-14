"""
matcher.py
Sketch (gesture strokes) -> 3D CAD model correspondence.

Pipeline
  1. View bank: render every CAD model from many viewpoints (orthographic).
     For each view keep its feature edges and silhouette outline in 2D, with
     every 2D edge point tied to its 3D point on the model and to its part.
  2. Normalise sketch and views the same way (bounding-box centre, divide by
     the longest side) and resample by arc length, so dwelling or drawing
     slowly does not weigh more.
  3. Coarse score for every (model, view):
        score = mean_trunc(d(sketch -> model edges))          precision
              + lambda * mean_trunc(d(model outline -> sketch))  coverage
  4. Refine the best views of each model with a constrained 2D similarity
     ICP (small rotation, bounded scale) and re-score.
  5. Rank models (softmax of -score), and for the best match report point
     correspondences (sketch point -> 3D model point + part), a part label
     per stroke, and gesture-quality metrics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from cad_models import build_models, project, view_direction, view_rotation

SPACING = 0.01     # resampling step in normalised units (sketch fits a unit box)
TRUNC = 0.2        # distances are truncated here so outliers cannot dominate


# --------------------------------------------------------------------------- geometry utils
def resample_polyline(p, step=SPACING):
    """Uniform arc-length resampling of a 2D or 3D polyline."""
    p = np.asarray(p, dtype=float)
    if len(p) < 2:
        return p.copy()
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-12:
        return p[:1].copy()
    t = np.linspace(0.0, s[-1], max(2, int(s[-1] / step) + 1))
    return np.stack([np.interp(t, s, p[:, i]) for i in range(p.shape[1])], axis=1)


def bbox_frame(points):
    lo, hi = points.min(0), points.max(0)
    scale = float((hi - lo).max())
    return (lo + hi) / 2.0, (scale if scale > 1e-12 else 1.0)


def aspect_ratio(points):
    w, h = points.max(0) - points.min(0)
    return float((h + 1e-9) / (w + 1e-9))


def _rot2(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


# --------------------------------------------------------------------------- data
@dataclass
class ViewData:
    model: str
    az: float
    el: float
    polylines: list          # [(M,2) normalised polyline, part index]
    edge2d: np.ndarray       # (N,2) dense edge points, normalised
    edge3d: np.ndarray       # (N,3) the same points on the 3D model
    edge_part: np.ndarray    # (N,)  part index
    sil_contours: list       # outline polylines, normalised
    sil: np.ndarray          # (K,2) resampled outline points
    aspect: float
    tree: cKDTree = field(default=None, repr=False)
    centre: np.ndarray = None    # 2D normalisation of this view (projected units)
    scale: float = 1.0


@dataclass
class SketchData:
    points: np.ndarray       # (P,2) resampled, normalised, y up
    stroke_ids: np.ndarray   # (P,)
    strokes: list            # normalised strokes (not resampled)
    centre: np.ndarray
    scale: float
    aspect: float

    @property
    def n_strokes(self):
        return len(self.strokes)


@dataclass
class Candidate:
    model: str
    view: ViewData
    score: float
    aligned: np.ndarray      # sketch points after ICP, in the view's frame
    transform: tuple         # (scale, rotation_rad, translation)


@dataclass
class MatchResult:
    sketch: SketchData
    ranking: list            # dicts: model, score, prob, az, el
    best: Candidate
    model: object            # cad_brep.BRepModel or cad_models.CADModel
    dist: np.ndarray         # per sketch point: distance to nearest model edge
    point_part: np.ndarray   # per sketch point: part index of that edge point
    point_2d: np.ndarray     # per sketch point: matched 2D edge point
    point_3d: np.ndarray     # per sketch point: matched 3D point on the model
    outline_dist: np.ndarray # per outline point: distance to the sketch
    strokes: list            # per stroke: dominant part and quality
    parts: list              # per part: share of sketch points
    missing_parts: list
    metrics: dict
    tau: float


# --------------------------------------------------------------------------- rendering
def render_view(model, az: float, el: float) -> ViewData:
    R = view_rotation(az, el)
    polys3d = model.polylines(view_direction(R))
    step3d = 0.004 * model.extent()
    e3, ep = [], []
    for poly, k in polys3d:
        d = resample_polyline(poly, step3d)
        e3.append(d)
        ep.append(np.full(len(d), k))
    e3 = np.vstack(e3)
    ep = np.concatenate(ep)
    e2 = project(e3, R)
    sil = model.silhouette(R)
    centre, scale = bbox_frame(np.vstack([e2] + sil))

    def norm(q):
        return (q - centre) / scale

    e2n = norm(e2)
    sil_c = [resample_polyline(norm(c)) for c in sil]
    v = ViewData(model.name, az, el,
                 polylines=[(norm(project(p, R)), k) for p, k in polys3d],
                 edge2d=e2n, edge3d=e3, edge_part=ep,
                 sil_contours=sil_c, sil=np.vstack(sil_c), aspect=aspect_ratio(e2n))
    v.tree = cKDTree(e2n)
    v.centre, v.scale = centre, scale
    return v


def prepare_sketch(strokes_px, min_points=2):
    """Strokes in image pixels (x right, y down) -> normalised SketchData."""
    strokes = [np.asarray(s, dtype=float)[:, :2] * [1.0, -1.0]
               for s in strokes_px if len(s) >= min_points]
    if not strokes:
        return None
    centre, scale = bbox_frame(np.vstack(strokes))
    norm = [(s - centre) / scale for s in strokes]
    pts, ids = [], []
    for i, s in enumerate(norm):
        r = resample_polyline(s)
        pts.append(r)
        ids.append(np.full(len(r), i))
    return SketchData(np.vstack(pts), np.concatenate(ids), norm, centre, scale,
                      aspect_ratio(np.vstack(norm)))


# --------------------------------------------------------------------------- scoring
def _score(dp, dc, lam):
    return float(np.minimum(dp, TRUNC).mean() + lam * np.minimum(dc, TRUNC).mean())


def _weighted_similarity(src, dst, w):
    w = w / w.sum()
    ms, md = w @ src, w @ dst
    X, Y = src - ms, dst - md
    cov = (Y * w[:, None]).T @ X
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1.0
    R = U @ D @ Vt
    var = float((w * (X ** 2).sum(1)).sum())
    s = float(np.trace(np.diag(S) @ D) / var) if var > 1e-12 else 1.0
    return s, math.atan2(R[1, 0], R[0, 0]), ms, md


def refine_alignment(sk, view, lam=0.5, iters=25, max_rot_deg=15.0,
                     scale_range=(0.8, 1.25), trim=0.85):
    """Constrained similarity ICP that moves the sketch onto the view."""
    s, th, t = 1.0, 0.0, np.zeros(2)
    cur = sk.copy()
    for _ in range(iters):
        dp, ip = view.tree.query(cur)
        keep = dp <= np.quantile(dp, trim)
        dc, ic = cKDTree(cur).query(view.sil)
        keepc = dc <= np.quantile(dc, trim)
        src = np.vstack([sk[keep], sk[ic[keepc]]])
        dst = np.vstack([view.edge2d[ip[keep]], view.sil[keepc]])
        w = np.concatenate([np.full(keep.sum(), 1.0 / max(keep.sum(), 1)),
                            np.full(keepc.sum(), lam / max(keepc.sum(), 1))])
        s, th, ms, md = _weighted_similarity(src, dst, w)
        s = float(np.clip(s, *scale_range))
        th = float(np.clip(th, -math.radians(max_rot_deg), math.radians(max_rot_deg)))
        Rm = _rot2(th)
        t = md - s * Rm @ ms
        new = s * sk @ Rm.T + t
        done = np.abs(new - cur).max() < 1e-4
        cur = new
        if done:
            break
    return cur, (s, th, t)


# --------------------------------------------------------------------------- view bank
class ViewBank:
    def __init__(self, models=None, azimuths=tuple(range(0, 360, 30)),
                 elevations=(0.0, 15.0, 30.0)):
        self.models = {m.name: m for m in (models or build_models())}
        self.views = {name: [render_view(m, az, el) for el in elevations for az in azimuths]
                      for name, m in self.models.items()}

    def match(self, strokes_px, lam=0.5, top_views=3, tau=0.03, temperature=0.01) -> MatchResult:
        sk = prepare_sketch(strokes_px)
        if sk is None:
            raise ValueError("The sketch is empty: draw at least one stroke.")
        sk_tree = cKDTree(sk.points)
        cands = []
        for name, views in self.views.items():
            coarse = []
            for v in views:
                dp, _ = v.tree.query(sk.points)
                dc, _ = sk_tree.query(v.sil)
                coarse.append(_score(dp, dc, lam))
            best = None
            for k in np.argsort(coarse)[:top_views]:
                v = views[k]
                aligned, T = refine_alignment(sk.points, v, lam)
                dp, _ = v.tree.query(aligned)
                dc, _ = cKDTree(aligned).query(v.sil)
                sc = _score(dp, dc, lam)
                if best is None or sc < best.score:
                    best = Candidate(name, v, sc, aligned, T)
            cands.append(best)
        cands.sort(key=lambda c: c.score)
        scores = np.array([c.score for c in cands])
        logits = np.exp(-(scores - scores.min()) / temperature)
        probs = logits / logits.sum()
        ranking = [dict(model=c.model, score=c.score, prob=float(p), az=c.view.az, el=c.view.el)
                   for c, p in zip(cands, probs)]
        return self._correspondence(sk, cands[0], ranking, tau)

    def _correspondence(self, sk, cand, ranking, tau) -> MatchResult:
        v, model = cand.view, self.models[cand.model]
        parts = model.parts
        dp, ip = v.tree.query(cand.aligned)
        dc, _ = cKDTree(cand.aligned).query(v.sil)
        pp = v.edge_part[ip]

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
        metrics = dict(
            precision_at_tau=prec,                          # sketch points lying on model edges
            recall_at_tau=rec,                              # model outline covered by the sketch
            f_score=2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0,
            chamfer_sketch_to_model=float(dp.mean()),
            chamfer_model_to_sketch=float(dc.mean()),
            aspect_ratio_error=float(abs(math.log(sk.aspect / v.aspect))),
            icp_scale=float(cand.transform[0]),
            icp_rotation_deg=float(math.degrees(cand.transform[1])),
            match_margin=float(ranking[1]["score"] - ranking[0]["score"]) if len(ranking) > 1 else 0.0,
        )
        return MatchResult(sk, ranking, cand, model, dp, pp, v.edge2d[ip], v.edge3d[ip], dc,
                           strokes, part_rows, missing, metrics, tau)


# --------------------------------------------------------------------------- synthetic sketches
def synthetic_sketch(model, rng, canvas=(960, 720), noise=0.012, keep_edges=0.6):
    """Draw a wobbly, partial sketch of a model from a random viewpoint
    (for demos and sanity checks; real gestures are messier)."""
    az, el = float(rng.uniform(0, 360)), float(rng.uniform(5, 30))
    v = render_view(model, az, el)
    strokes = [c for c in v.sil_contours if rng.random() < 0.95]
    strokes += [p for p, _ in v.polylines if rng.random() < keep_edges]
    A = _rot2(math.radians(rng.uniform(-6, 6))) @ np.diag(rng.uniform(0.92, 1.08, 2))
    W, H = canvas
    S = 0.75 * min(W, H)
    out = []
    for s in strokes:
        r = resample_polyline(s, 0.006)
        if len(r) < 2:
            continue
        n = len(r)
        knots = max(2, n // 15)
        drift = np.stack([np.interp(np.linspace(0, knots - 1, n), np.arange(knots),
                                    rng.normal(0, noise, knots)) for _ in range(2)], 1)
        r = (r + drift + rng.normal(0, noise * 0.15, (n, 2))) @ A.T
        out.append(np.stack([W / 2 + r[:, 0] * S, H / 2 - r[:, 1] * S], 1))
    return out, (az, el)


def evaluate(bank: ViewBank, n_per_model=10, seed=0):
    rng = np.random.default_rng(seed)
    names = list(bank.models)
    conf = np.zeros((len(names), len(names)), int)
    top3 = 0
    for i, name in enumerate(names):
        for _ in range(n_per_model):
            strokes, _ = synthetic_sketch(bank.models[name], rng)
            order = [r["model"] for r in bank.match(strokes).ranking]
            conf[i, names.index(order[0])] += 1
            top3 += name in order[:3]
    total = n_per_model * len(names)
    return dict(names=names, confusion=conf, top1=np.trace(conf) / total, top3=top3 / total)
