"""
cad_models.py
Parametric, CAD-like object models built from solid primitives
(boxes, frusta/cylinders, swept-tube arcs).

Every primitive carries a *part* name (seat, leg_fl, backrest, ...), so a
sketch-to-model correspondence can be reported per part.

Conventions: metres, y is up, the object stands on y = 0, its front faces +z.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- helpers
def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _basis(axis):
    """Unit axis a and two unit vectors u, w spanning the plane normal to a."""
    a = _unit(axis)
    helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = _unit(np.cross(a, helper))
    w = np.cross(a, u)
    return a, u, w


def _rot_y(deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def view_rotation(az_deg: float, el_deg: float) -> np.ndarray:
    """World -> camera rotation of an orthographic camera orbiting the object.
    az = 0 looks at the front (+z side), az = 90 at the right (+x) side,
    el > 0 looks down from above."""
    a, e = math.radians(az_deg), math.radians(el_deg)
    ry = np.array([[math.cos(a), 0.0, -math.sin(a)],
                   [0.0, 1.0, 0.0],
                   [math.sin(a), 0.0, math.cos(a)]])
    rx = np.array([[1.0, 0.0, 0.0],
                   [0.0, math.cos(e), -math.sin(e)],
                   [0.0, math.sin(e), math.cos(e)]])
    return rx @ ry


def view_direction(R: np.ndarray) -> np.ndarray:
    """Direction the camera looks along, in world coordinates."""
    return R.T @ np.array([0.0, 0.0, -1.0])


def project(points, R) -> np.ndarray:
    """Orthographic projection: world points (N,3) -> image-plane points (N,2), y up."""
    return (np.asarray(points, dtype=float) @ R.T)[:, :2]


def _quads_to_tris(quads):
    tris = []
    for a, b, c, d in quads:
        tris += [[a, b, c], [a, c, d]]
    return np.array(tris, dtype=int)


# --------------------------------------------------------------------------- primitives
class Primitive:
    """Base class. Subclasses define feature_edges, hull_points and mesh."""
    convex = True

    def feature_edges(self):          # view-independent 3D polylines
        raise NotImplementedError

    def view_edges(self, view_dir):   # view-dependent silhouette lines
        return []

    def hull_points(self):            # points whose projection outlines the primitive
        raise NotImplementedError

    def mesh(self):                   # (V, F) triangle mesh for OBJ export
        raise NotImplementedError


@dataclass
class Box(Primitive):
    center: tuple
    size: tuple
    part: str
    yaw: float = 0.0

    def corners(self):
        half = np.asarray(self.size, dtype=float) / 2.0
        signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        return (signs * half) @ _rot_y(self.yaw).T + np.asarray(self.center, dtype=float)

    def feature_edges(self):
        c = self.corners()
        # corner index bits: x=4, y=2, z=1 -> an edge joins corners differing in one bit
        return [np.stack([c[a], c[b]]) for a in range(8) for b in range(a + 1, 8)
                if bin(a ^ b).count("1") == 1]

    def hull_points(self):
        return self.corners()

    def mesh(self):
        quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1],
                 [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
        return self.corners(), _quads_to_tris(quads)


@dataclass
class Frustum(Primitive):
    """Truncated cone (a cylinder when r0 == r1) along an arbitrary axis."""
    base: tuple          # centre of the bottom cap
    r0: float            # bottom radius
    r1: float            # top radius
    height: float
    part: str
    axis: tuple = (0.0, 1.0, 0.0)
    n: int = 48

    def _geometry(self):
        a, u, w = _basis(self.axis)
        t = np.linspace(0.0, 2.0 * np.pi, self.n, endpoint=False)
        circle = np.outer(np.cos(t), u) + np.outer(np.sin(t), w)
        b = np.asarray(self.base, dtype=float)
        top = b + a * self.height
        return b + self.r0 * circle, top + self.r1 * circle, a, b, top

    def feature_edges(self):
        lo, hi, *_ = self._geometry()
        return [np.vstack([lo, lo[:1]]), np.vstack([hi, hi[:1]])]

    def view_edges(self, view_dir):
        _, _, a, b, top = self._geometry()
        d = np.cross(a, view_dir)
        n = np.linalg.norm(d)
        if n < 1e-3:                      # looking straight along the axis
            return []
        d /= n
        return [np.stack([b + s * self.r0 * d, top + s * self.r1 * d]) for s in (-1.0, 1.0)]

    def hull_points(self):
        lo, hi, *_ = self._geometry()
        return np.vstack([lo, hi])

    def mesh(self):
        lo, hi, _, b, top = self._geometry()
        n = self.n
        V = np.vstack([lo, hi, b, top])
        F = []
        for i in range(n):
            j = (i + 1) % n
            F += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
        return V, np.array(F, dtype=int)


@dataclass
class TubeArc(Primitive):
    """A tube swept along a circular arc (handles, rings)."""
    center: tuple
    radius: float        # arc (major) radius
    tube: float          # tube (minor) radius
    u: tuple             # arc plane: point(t) = center + radius*(cos t * u + sin t * v)
    v: tuple
    t0: float            # degrees
    t1: float
    part: str
    n: int = 40
    convex = False

    def centreline(self):
        t = np.radians(np.linspace(self.t0, self.t1, self.n))
        u, v = _unit(self.u), _unit(self.v)
        return np.asarray(self.center, dtype=float) + self.radius * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v))

    def _radial(self, cl):
        r = cl - np.asarray(self.center, dtype=float)
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    def feature_edges(self):
        cl = self.centreline()
        r = self._radial(cl)
        return [cl + self.tube * r, cl - self.tube * r]

    def hull_points(self):
        return self.centreline()

    def mesh(self, m: int = 12):
        cl = self.centreline()
        radial = self._radial(cl)
        normal = _unit(np.cross(_unit(self.u), _unit(self.v)))
        phi = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False)
        V = np.vstack([p + self.tube * (np.outer(np.cos(phi), r) + np.outer(np.sin(phi), normal))
                       for p, r in zip(cl, radial)])
        closed = abs(self.t1 - self.t0) >= 359.9
        F = []
        for i in range(len(cl) if closed else len(cl) - 1):
            i2 = (i + 1) % len(cl)
            for k in range(m):
                k2 = (k + 1) % m
                a, b, c, d = i * m + k, i * m + k2, i2 * m + k2, i2 * m + k
                F += [[a, b, c], [a, c, d]]
        return V, np.array(F, dtype=int)


# --------------------------------------------------------------------------- model
@dataclass
class CADModel:
    name: str
    prims: list

    @property
    def parts(self):
        seen = []
        for p in self.prims:
            if p.part not in seen:
                seen.append(p.part)
        return seen

    def extent(self) -> float:
        pts = np.vstack([p.hull_points() for p in self.prims])
        return float((pts.max(0) - pts.min(0)).max())

    # common interface shared with cad_brep.BRepModel
    def polylines(self, view_dir):
        return model_polylines(self, view_dir)

    def silhouette(self, R):
        return silhouette_contours(self, R)


def model_polylines(model: CADModel, view_dir):
    """All 3D edge polylines (feature edges + silhouette lines) with part index."""
    parts = model.parts
    out = []
    for prim in model.prims:
        k = parts.index(prim.part)
        for poly in list(prim.feature_edges()) + list(prim.view_edges(view_dir)):
            out.append((np.asarray(poly, dtype=float), k))
    return out


def silhouette_contours(model: CADModel, R, res: int = 256):
    """Outline (outer boundary and holes) of the projected model, as 2D polylines."""
    projected = [(prim, project(prim.hull_points(), R)) for prim in model.prims]
    allp = np.vstack([h for _, h in projected])
    lo = allp.min(0)
    span = max(float((allp.max(0) - lo).max()), 1e-9)
    margin = 0.06 * res
    scale = (res - 2 * margin) / span
    mask = np.zeros((res, res), np.uint8)
    for prim, h in projected:
        px = np.round((h - lo) * scale + margin).astype(np.int32)
        if prim.convex:
            cv2.fillConvexPoly(mask, cv2.convexHull(px), 255)
        else:
            thick = max(2, int(round(2 * prim.tube * scale)))
            cv2.polylines(mask, [px.reshape(-1, 1, 2)], False, 255, thick)
    return contours_from_mask(mask, lo, scale, margin)


def contours_from_mask(mask, lo, scale, margin):
    """Outline (outer boundary and holes) of a filled projection mask, in projection units."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        if len(c) < 12:
            continue
        pts = (c[:, 0, :].astype(float) - margin) / scale + lo
        out.append(np.vstack([pts, pts[:1]]))
    return out


# --------------------------------------------------------------------------- catalogue
def _legs(x, z, y0, y1, w):
    names = {(-1, 1): "fl", (1, 1): "fr", (-1, -1): "bl", (1, -1): "br"}
    return [Box((sx * x, (y0 + y1) / 2, sz * z), (w, y1 - y0, w), f"leg_{names[(sx, sz)]}")
            for sx in (-1, 1) for sz in (-1, 1)]


def chair():
    p = _legs(0.19, 0.19, 0.0, 0.43, 0.04)
    p += [Box((0, 0.455, 0), (0.46, 0.05, 0.46), "seat"),
          Box((-0.2, 0.68, -0.21), (0.04, 0.40, 0.04), "back_post_l"),
          Box((0.2, 0.68, -0.21), (0.04, 0.40, 0.04), "back_post_r"),
          Box((0, 0.78, -0.21), (0.36, 0.20, 0.03), "backrest")]
    return CADModel("chair", p)


def sofa():
    p = _legs(0.85, 0.35, 0.0, 0.08, 0.05)
    p += [Box((0, 0.21, 0), (1.9, 0.26, 0.85), "base"),
          Box((-0.4, 0.41, 0.1), (0.78, 0.14, 0.62), "cushion_l"),
          Box((0.4, 0.41, 0.1), (0.78, 0.14, 0.62), "cushion_r"),
          Box((0, 0.60, -0.325), (1.6, 0.52, 0.2), "backrest"),
          Box((-0.875, 0.47, 0), (0.15, 0.26, 0.85), "arm_l"),
          Box((0.875, 0.47, 0), (0.15, 0.26, 0.85), "arm_r")]
    return CADModel("sofa", p)


def table():
    p = _legs(0.54, 0.29, 0.0, 0.72, 0.06)
    p += [Box((0, 0.745, 0), (1.2, 0.05, 0.7), "top"),
          Box((0, 0.67, 0.30), (1.02, 0.08, 0.02), "apron_front"),
          Box((0, 0.67, -0.30), (1.02, 0.08, 0.02), "apron_back")]
    return CADModel("table", p)


def almirah():
    p = [Box((0, 0.05, 0), (1.0, 0.1, 0.55), "plinth"),
         Box((0, 1.0, 0), (1.0, 1.8, 0.55), "body"),
         Box((0, 1.94, 0), (1.06, 0.08, 0.6), "cornice"),
         Box((-0.245, 1.0, 0.285), (0.48, 1.74, 0.02), "door_l"),
         Box((0.245, 1.0, 0.285), (0.48, 1.74, 0.02), "door_r"),
         Box((-0.04, 1.0, 0.31), (0.02, 0.25, 0.03), "handle_l"),
         Box((0.04, 1.0, 0.31), (0.02, 0.25, 0.03), "handle_r")]
    return CADModel("almirah", p)


def cup():
    p = [Frustum((0, 0, 0), 0.034, 0.044, 0.095, "body"),
         TubeArc((0.04, 0.05, 0), 0.026, 0.006, (1, 0, 0), (0, 1, 0), -80, 80, "handle")]
    return CADModel("cup", p)


def bottle():
    p = [Frustum((0, 0, 0), 0.04, 0.04, 0.19, "body"),
         Frustum((0, 0.19, 0), 0.04, 0.015, 0.06, "shoulder"),
         Frustum((0, 0.25, 0), 0.015, 0.015, 0.05, "neck"),
         Frustum((0, 0.30, 0), 0.017, 0.017, 0.025, "cap")]
    return CADModel("bottle", p)


def stool():
    p = [Frustum((0, 0.43, 0), 0.18, 0.18, 0.04, "seat")]
    for k, ang in enumerate((45, 135, 225, 315)):
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        base = np.array([0.17 * c, 0.0, 0.17 * s])
        top = np.array([0.12 * c, 0.43, 0.12 * s])
        d = top - base
        p.append(Frustum(tuple(base), 0.015, 0.013, float(np.linalg.norm(d)), f"leg_{k + 1}", axis=tuple(d)))
    p.append(TubeArc((0, 0.18, 0), 0.15, 0.008, (1, 0, 0), (0, 0, 1), 0, 360, "foot_ring"))
    return CADModel("stool", p)


def bed():
    p = _legs(0.75, 0.95, 0.0, 0.1, 0.06)
    p += [Box((0, 0.22, 0), (1.6, 0.24, 2.0), "frame"),
          Box((0, 0.43, 0.02), (1.54, 0.18, 1.94), "mattress"),
          Box((0, 0.55, -1.02), (1.6, 1.1, 0.06), "headboard"),
          Box((0, 0.30, 1.02), (1.6, 0.6, 0.05), "footboard"),
          Box((-0.38, 0.57, -0.78), (0.6, 0.1, 0.35), "pillow_l"),
          Box((0.38, 0.57, -0.78), (0.6, 0.1, 0.35), "pillow_r")]
    return CADModel("bed", p)


def bookshelf():
    W, H, D, t = 0.9, 1.8, 0.3, 0.03
    p = [Box((-(W - t) / 2, H / 2, 0), (t, H, D), "side_l"),
         Box(((W - t) / 2, H / 2, 0), (t, H, D), "side_r"),
         Box((0, H - t / 2, 0), (W, t, D), "top"),
         Box((0, 0.04, 0), (W - 2 * t, 0.08, D), "bottom"),
         Box((0, H / 2, -D / 2 + 0.005), (W - 2 * t, H, 0.01), "back")]
    for k, y in enumerate((0.45, 0.80, 1.15, 1.50)):
        p.append(Box((0, y, 0.005), (W - 2 * t, 0.02, D - 0.01), f"shelf_{k + 1}"))
    return CADModel("bookshelf", p)


def kettle():
    p = [Frustum((0, 0, 0), 0.095, 0.075, 0.16, "body"),
         Frustum((0, 0.16, 0), 0.075, 0.05, 0.02, "lid"),
         Frustum((0, 0.18, 0), 0.012, 0.012, 0.015, "knob"),
         Frustum((0.085, 0.04, 0), 0.018, 0.008, 0.13, "spout", axis=(1.0, 1.3, 0.0)),
         TubeArc((0, 0.17, 0), 0.075, 0.008, (1, 0, 0), (0, 1, 0), 15, 165, "handle")]
    return CADModel("kettle", p)


MODEL_BUILDERS = {f.__name__: f for f in
                  (chair, sofa, table, almirah, cup, bottle, stool, bed, bookshelf, kettle)}
MODEL_NAMES = list(MODEL_BUILDERS)


def build_models(names=None):
    return [MODEL_BUILDERS[n]() for n in (names or MODEL_NAMES)]


def export_obj(model: CADModel, path):
    """Write the model as a Wavefront OBJ with one group per part."""
    lines = [f"# {model.name} - generated by cad_models.py (metres, y up)", f"o {model.name}"]
    offset = 1
    for prim in model.prims:
        V, F = prim.mesh()
        lines.append(f"g {prim.part}")
        lines += [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in V]
        lines += [f"f {a + offset} {b + offset} {c + offset}" for a, b, c in F]
        offset += len(V)
    Path(path).write_text("\n".join(lines) + "\n")
