"""
cad_brep.py
True B-rep CAD models (OpenCascade kernel via CadQuery) for the 10 object classes.

Each model is a *construction sequence* of CAD operations, stored as data in
MODEL_SPECS:
    extrude  - sketch (rectangle / circle) on a plane, extruded
    revolve  - closed profile (lines + splines) revolved about the vertical axis
    loft     - loft between two circles (tapered legs, spout)
    sweep    - circle swept along a circular arc (handles, rings)
build_brep_models() runs the sequences with CadQuery and gives one solid per
part. export_step() writes a STEP assembly with part names and colours;
export_sequence() writes the sequence as JSON (a DeepCAD-style CAD program).

For matching, BRepModel has the same interface as cad_models.CADModel:
    .name  .parts  .extent()  .polylines(view_dir)  .silhouette(R)
The edges come from the B-rep topology of the solids (lines, circles,
B-splines), with seam and degenerate edges removed. A triangulation of the
B-rep is used only to draw what any CAD viewer needs one for: the projected
outline, and the view-dependent silhouette of curved faces.

Conventions: metres, y up, objects stand on y = 0, front faces +z.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np
import cadquery as cq
from OCP.BRep import BRep_Tool

from cad_models import contours_from_mask, project


# --------------------------------------------------------------------------- spec helpers
def ext_box(part, center, size, yaw=0.0):
    """Box as a rectangle sketched on a horizontal plane and extruded upwards."""
    cx, cy, cz = center
    sx, sy, sz = size
    return dict(part=part, op="extrude",
                plane=dict(origin=[cx, cy - sy / 2, cz], normal=[0, 1, 0], yaw=yaw),
                sketch=dict(type="rect", w=sx, d=sz), distance=sy)


def ext_cyl(part, base, r, h):
    return dict(part=part, op="extrude", plane=dict(origin=list(base), normal=[0, 1, 0], yaw=0.0),
                sketch=dict(type="circle", r=r), distance=h)


def loft(part, base, direction, length, r0, r1):
    d = np.asarray(direction, float)
    top = np.asarray(base, float) + d / np.linalg.norm(d) * length
    return dict(part=part, op="loft", base=list(base), top=top.round(5).tolist(), r0=r0, r1=r1)


def revolve(part, start, segments, axis_origin=(0, 0, 0), angle=360.0):
    """Profile in the (radius, height) plane: start point, then ["line"|"spline", points]."""
    return dict(part=part, op="revolve", start=list(start), segments=segments,
                axis_origin=list(axis_origin), angle=angle)


def sweep_arc(part, center, radius, tube, u, v, t0, t1):
    return dict(part=part, op="sweep", profile=dict(type="circle", r=tube),
                path=dict(type="arc", center=list(center), radius=radius, u=list(u), v=list(v), t0=t0, t1=t1))


def _legs(x, z, y0, y1, w):
    names = {(-1, 1): "fl", (1, 1): "fr", (-1, -1): "bl", (1, -1): "br"}
    return [ext_box(f"leg_{names[(sx, sz)]}", (sx * x, (y0 + y1) / 2, sz * z), (w, y1 - y0, w))
            for sx in (-1, 1) for sz in (-1, 1)]


# --------------------------------------------------------------------------- the 10 models
def _specs():
    S = {}
    S["chair"] = _legs(0.19, 0.19, 0.0, 0.43, 0.04) + [
        ext_box("seat", (0, 0.455, 0), (0.46, 0.05, 0.46)),
        ext_box("back_post_l", (-0.2, 0.68, -0.21), (0.04, 0.40, 0.04)),
        ext_box("back_post_r", (0.2, 0.68, -0.21), (0.04, 0.40, 0.04)),
        ext_box("backrest", (0, 0.78, -0.21), (0.36, 0.20, 0.03))]
    S["sofa"] = _legs(0.85, 0.35, 0.0, 0.08, 0.05) + [
        ext_box("base", (0, 0.21, 0), (1.9, 0.26, 0.85)),
        ext_box("cushion_l", (-0.4, 0.41, 0.1), (0.78, 0.14, 0.62)),
        ext_box("cushion_r", (0.4, 0.41, 0.1), (0.78, 0.14, 0.62)),
        ext_box("backrest", (0, 0.60, -0.325), (1.6, 0.52, 0.2)),
        ext_box("arm_l", (-0.875, 0.47, 0), (0.15, 0.26, 0.85)),
        ext_box("arm_r", (0.875, 0.47, 0), (0.15, 0.26, 0.85))]
    S["table"] = _legs(0.54, 0.29, 0.0, 0.72, 0.06) + [
        ext_box("top", (0, 0.745, 0), (1.2, 0.05, 0.7)),
        ext_box("apron_front", (0, 0.67, 0.30), (1.02, 0.08, 0.02)),
        ext_box("apron_back", (0, 0.67, -0.30), (1.02, 0.08, 0.02))]
    S["almirah"] = [
        ext_box("plinth", (0, 0.05, 0), (1.0, 0.1, 0.55)),
        ext_box("body", (0, 1.0, 0), (1.0, 1.8, 0.55)),
        ext_box("cornice", (0, 1.94, 0), (1.06, 0.08, 0.6)),
        ext_box("door_l", (-0.245, 1.0, 0.285), (0.48, 1.74, 0.02)),
        ext_box("door_r", (0.245, 1.0, 0.285), (0.48, 1.74, 0.02)),
        ext_box("handle_l", (-0.04, 1.0, 0.31), (0.02, 0.25, 0.03)),
        ext_box("handle_r", (0.04, 1.0, 0.31), (0.02, 0.25, 0.03))]
    S["cup"] = [   # hollow cup: wall profile revolved, handle swept
        revolve("body", (0, 0), [["line", [[0.034, 0], [0.044, 0.095], [0.040, 0.095],
                                           [0.030, 0.006], [0, 0.006]]]]),
        sweep_arc("handle", (0.040, 0.05, 0), 0.026, 0.006, (1, 0, 0), (0, 1, 0), -80, 80)]
    S["bottle"] = [
        revolve("body", (0, 0), [["line", [[0.04, 0], [0.04, 0.19]]],
                                 ["spline", [[0.03, 0.228], [0.015, 0.25]]],
                                 ["line", [[0.015, 0.29], [0, 0.29]]]]),
        ext_cyl("cap", (0, 0.29, 0), 0.017, 0.035)]
    S["stool"] = [ext_cyl("seat", (0, 0.43, 0), 0.18, 0.04)]
    for k, ang in enumerate((45, 135, 225, 315)):
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        base, top = np.array([0.17 * c, 0, 0.17 * s]), np.array([0.12 * c, 0.43, 0.12 * s])
        S["stool"].append(loft(f"leg_{k + 1}", base.round(5).tolist(), top - base,
                               float(np.linalg.norm(top - base)), 0.015, 0.013))
    S["stool"].append(sweep_arc("foot_ring", (0, 0.18, 0), 0.15, 0.008, (1, 0, 0), (0, 0, 1), 0, 360))
    S["bed"] = _legs(0.75, 0.95, 0.0, 0.1, 0.06) + [
        ext_box("frame", (0, 0.22, 0), (1.6, 0.24, 2.0)),
        ext_box("mattress", (0, 0.43, 0.02), (1.54, 0.18, 1.94)),
        ext_box("headboard", (0, 0.55, -1.02), (1.6, 1.1, 0.06)),
        ext_box("footboard", (0, 0.30, 1.02), (1.6, 0.6, 0.05)),
        ext_box("pillow_l", (-0.38, 0.57, -0.78), (0.6, 0.1, 0.35)),
        ext_box("pillow_r", (0.38, 0.57, -0.78), (0.6, 0.1, 0.35))]
    W, H, D, t = 0.9, 1.8, 0.3, 0.03
    S["bookshelf"] = [
        ext_box("side_l", (-(W - t) / 2, H / 2, 0), (t, H, D)),
        ext_box("side_r", ((W - t) / 2, H / 2, 0), (t, H, D)),
        ext_box("top", (0, H - t / 2, 0), (W, t, D)),
        ext_box("bottom", (0, 0.04, 0), (W - 2 * t, 0.08, D)),
        ext_box("back", (0, H / 2, -D / 2 + 0.005), (W - 2 * t, H, 0.01))] + [
        ext_box(f"shelf_{k + 1}", (0, y, 0.005), (W - 2 * t, 0.02, D - 0.01))
        for k, y in enumerate((0.45, 0.80, 1.15, 1.50))]
    S["kettle"] = [
        revolve("body", (0, 0), [["line", [[0.09, 0]]],
                                 ["spline", [[0.098, 0.06], [0.09, 0.12], [0.075, 0.16]]],
                                 ["line", [[0, 0.16]]]]),
        revolve("lid", (0, 0.16), [["line", [[0.075, 0.16], [0.05, 0.18], [0, 0.18]]]]),
        ext_cyl("knob", (0, 0.18, 0), 0.012, 0.015),
        loft("spout", (0.085, 0.04, 0), (1.0, 1.3, 0.0), 0.13, 0.018, 0.008),
        sweep_arc("handle", (0, 0.17, 0), 0.075, 0.008, (1, 0, 0), (0, 1, 0), 15, 165)]
    return {name: dict(name=name, units="m", up="+y", front="+z", ops=ops) for name, ops in S.items()}


MODEL_SPECS = _specs()
MODEL_NAMES = list(MODEL_SPECS)


# --------------------------------------------------------------------------- CAD kernel ops
def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _plane(origin, normal, yaw=0.0):
    n = _unit(normal)
    if abs(n[1]) > 0.9:
        a = math.radians(yaw)
        xdir = np.array([math.cos(a), 0.0, -math.sin(a)])
    else:
        xdir = _unit(np.cross([0.0, 1.0, 0.0], n))
    return cq.Plane(origin=tuple(map(float, origin)), xDir=tuple(map(float, xdir)), normal=tuple(map(float, n)))


def build_op(op) -> cq.Shape:
    kind = op["op"]
    if kind == "extrude":
        wp = cq.Workplane(_plane(**op["plane"]))
        sk = op["sketch"]
        wp = wp.rect(sk["w"], sk["d"]) if sk["type"] == "rect" else wp.circle(sk["r"])
        return wp.extrude(op["distance"]).val()
    if kind == "loft":
        b, t = np.asarray(op["base"], float), np.asarray(op["top"], float)
        h = float(np.linalg.norm(t - b))
        return (cq.Workplane(_plane(b, t - b)).circle(op["r0"])
                .workplane(offset=h).circle(op["r1"]).loft(combine=True).val())
    if kind == "revolve":
        wp = cq.Workplane("XY").moveTo(*op["start"])
        for seg, pts in op["segments"]:
            if seg == "line":
                for p in pts:
                    wp = wp.lineTo(*p)
            else:
                wp = wp.spline([tuple(p) for p in pts], includeCurrent=True)
        solid = wp.close().revolve(op["angle"], (0, 0, 0), (0, 1, 0)).val()
        return solid.translate(cq.Vector(*op["axis_origin"]))
    if kind == "sweep":
        p = op["path"]
        u, v = _unit(p["u"]), _unit(p["v"])
        a0 = math.radians(p["t0"])
        radial = math.cos(a0) * u + math.sin(a0) * v
        tangent = -math.sin(a0) * u + math.cos(a0) * v
        # circle profile in the plane normal to the path at its start, swept round the arc axis
        plane = cq.Plane(origin=tuple(p["center"]), xDir=tuple(radial), normal=tuple(tangent))
        return (cq.Workplane(plane).moveTo(p["radius"], 0).circle(op["profile"]["r"])
                .revolve(p["t1"] - p["t0"], (0, 0, 0), (0, -1, 0)).val())
    raise ValueError(f"unknown CAD op {kind}")


def _seam_or_degenerate(shape):
    bad = []
    for f in shape.Faces():
        for e in f.Edges():
            if BRep_Tool.IsClosed_s(e.wrapped, f.wrapped) or BRep_Tool.Degenerated_s(e.wrapped):
                bad.append(e)
    return bad


# --------------------------------------------------------------------------- model
class BRepModel:
    def __init__(self, spec: dict):
        self.spec = spec
        self.name = spec["name"]
        self.solids = [(op["part"], build_op(op)) for op in spec["ops"]]
        self.parts = []
        for name, _ in self.solids:
            if name not in self.parts:
                self.parts.append(name)
        bb = cq.Compound.makeCompound([s for _, s in self.solids]).BoundingBox()
        self._extent = max(bb.xlen, bb.ylen, bb.zlen)

        step, tol = 0.004 * self._extent, 0.002 * self._extent
        self._edges, self._meshes, self._smooth = [], [], []
        for name, shape in self.solids:
            k = self.parts.index(name)
            bad = _seam_or_degenerate(shape)
            for e in shape.Edges():                       # B-rep topological edges
                if any(e.isSame(b) for b in bad):
                    continue
                L = e.Length()
                if L < 1e-9:
                    continue
                ts = np.linspace(0.0, 1.0, max(2, int(math.ceil(L / step)) + 1))
                self._edges.append((np.array([e.positionAt(t).toTuple() for t in ts]), k))
            V, T = shape.tessellate(2.5 * tol, 0.5)        # display triangulation
            V = np.array([p.toTuple() for p in V])
            T = np.asarray(T, dtype=int)
            _, first, inv = np.unique(np.round(V / (1e-6 * self._extent)).astype(np.int64),
                                      axis=0, return_index=True, return_inverse=True)
            V, T = V[first], inv.reshape(-1)[T]
            tn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
            self._meshes.append((V, T, tn))
            self._smooth.append(self._smooth_edges(V, T, k))

    @staticmethod
    def _smooth_edges(V, T, k, max_angle=35.0):
        """Mesh edges inside curved faces (candidate view-dependent silhouettes)."""
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
        E = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
        tri = np.tile(np.arange(len(T)), 3)
        uniq, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        order = np.argsort(inv, kind="stable")
        starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        sel = cnt == 2
        t1, t2 = tri[order[starts[sel]]], tri[order[starts[sel] + 1]]
        smooth = (n[t1] * n[t2]).sum(1) > math.cos(math.radians(max_angle))
        e = uniq[sel][smooth]
        return V[e[:, 0]], V[e[:, 1]], n[t1][smooth], n[t2][smooth], k

    def extent(self):
        return self._extent

    def polylines(self, view_dir):
        out = list(self._edges)
        for P0, P1, N1, N2, k in self._smooth:
            m = (N1 @ view_dir) * (N2 @ view_dir) < 0
            out += [(np.stack([a, b]), k) for a, b in zip(P0[m], P1[m])]
        return out

    def silhouette(self, R, res=256):
        vdir = R.T @ np.array([0.0, 0.0, -1.0])
        # front-facing triangles are enough for the outline of closed solids
        proj = [(project(V, R), T[tn @ vdir <= 0]) for V, T, tn in self._meshes]
        allp = np.vstack([project(V, R) for V, _, _ in self._meshes])
        lo = allp.min(0)
        span = max(float((allp.max(0) - lo).max()), 1e-9)
        margin = 0.06 * res
        scale = (res - 2 * margin) / span
        mask = np.zeros((res, res), np.uint8)
        for p, T in proj:
            px = np.round((p - lo) * scale + margin).astype(np.int32)
            for tri in px[T]:
                cv2.fillConvexPoly(mask, tri, 255)
        return contours_from_mask(mask, lo, scale, margin)


def build_brep_models(names=None):
    return [BRepModel(MODEL_SPECS[n]) for n in (names or MODEL_NAMES)]


# --------------------------------------------------------------------------- export
_COLOURS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
            (140, 86, 75), (227, 119, 194), (23, 190, 207), (188, 189, 34), (0, 0, 128),
            (128, 128, 0), (255, 0, 255)]


def export_step(model: BRepModel, path):
    """STEP assembly, one named and coloured solid per part."""
    assy = cq.Assembly(name=model.name)
    for i, (name, shape) in enumerate(model.solids):
        r, g, b = _COLOURS[model.parts.index(name) % len(_COLOURS)]
        assy.add(shape, name=f"{name}" if i == model.parts.index(name) else f"{name}_{i}",
                 color=cq.Color(r / 255, g / 255, b / 255))
    if hasattr(assy, "export"):
        assy.export(str(path))
    else:
        assy.save(str(path))


def export_sequence(model: BRepModel, path):
    """The construction sequence (CAD program) as JSON."""
    Path(path).write_text(json.dumps(copy.deepcopy(model.spec), indent=1))
