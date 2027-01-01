"""Kinetic Marble Race Tower - Rev 2 (units: mm, Z up, front = -Y).

    ..\\..\\.venv\\Scripts\\python.exe build_rev2.py                       # build + verify -> out/
    ... build_rev2.py --out ../trial --set LOWER_FUNNEL_THROAT_DIA=18     # what-if build

Two lanes race from the crown to a twin finish tray, one lane in each rotation sense:

  Lane A (counter-clockwise)            Lane B (clockwise)
  388  launch cradle, outer helix       388  launch cradle, inner helix
  322  STEEP DROP across the front      306  tangential entry -> UPPER VORTEX FUNNEL
  268  banked outer sweep <- FIX 1      206  5 deg transfer chute  <- FIX 2
  182  tangential entry -> LOWER        160  hairpin in / inner return / hairpin out
       VORTEX FUNNEL      <- 11.4 bore   85  banked turn -> sprint -> finish pocket B
  104  S-curve, banked turn -> sprint -> finish pocket A

Every track is a U-channel swept along a *path* = the centre of the U's round floor, so a marble
at rest sits (CHANNEL_R - MARBLE_R) below the path and banking rolls the channel around the path
without moving the marble.

Changes from Rev 1, whose simulation finished 0 of 6 marbles:
  FIX 1  Lane A left the unbanked outer sweep at ~1.06 m/s (3/3 derailed near [100, -40, 254.5]).
         Bank 0 -> 25 deg, outer wall 3.2 -> 14 mm, both blended in and out over 28 mm.
  FIX 2  Lane B stalled on the 0.8 deg transfer chute at [-16.8, -62.0, 201.4] (3/3 stalled).
         Slope 0.8 -> 5 deg; rolling resistance needs about 1.4 deg.
  OPEN   The lower funnel bore is still 11.4 mm, narrower than the 12 mm marble. No Rev 1 marble got
         that far, so the telemetry says nothing about it; see flaw_3_jam in meta.json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import manifold3d
import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from build123d import (Align, Axis, Box, Cylinder, Edge,
                       Plane, Pos, Rot, Shell, Solid, Vector, Wire, chamfer, export_step,
                       extrude, make_face, revolve)

# =============================================================================================
# PARAMETERS
# =============================================================================================
# ---- The values under test from revision to revision -----------------------------------------
BANK_ANGLE_DEG = 25.0           # FIX 1: bank of lane A's fast outer sweep        (Rev 1: 0)
OUTER_WALL_H = 14.0             # FIX 1: outer wall height above the floor there  (Rev 1: 3.2)
TRANSFER_SLOPE_DEG = 5.0        # FIX 2: slope of lane B's transfer chute         (Rev 1: 0.8)
LOWER_FUNNEL_THROAT_DIA = 11.4  # unchanged: bore under the lower funnel, still < marble dia
REV1_VALUES = dict(BANK_ANGLE_DEG=0.0, OUTER_WALL_H=3.2, TRANSFER_SLOPE_DEG=0.8, LOWER_FUNNEL_THROAT_DIA=11.4)

# ---- Marble and channel ----------------------------------------------------------------------
MARBLE_R = 6.0
CHANNEL_W = 15.5                # inside width; the floor is a half-round of the same diameter
WALL_T = 2.4
WALL_H = 11.5                   # standard wall height above the lowest point of the floor
TALL_WALL_H = 14.5              # hairpins and launch cradles
CUP_WALL_H = 18.0               # catch cups under the funnels
MAX_BANK_DEG = 22.0             # auto-banking limit for every sweep except the fix 1 sweep
BANK_DESIGN_SPEED = 550.0       # mm/s used by auto-banking

# ---- Envelope, base, crown -------------------------------------------------------------------
TOWER_H = 400.0
BASE_D, BASE_H = 198.0, 10.0
CROWN_Z = 391.0
PATH_TOP_Z = 386.0

# ---- Lane plan geometry ----------------------------------------------------------------------
A_HELIX_R = 83.5                # lane A upper helix (outer)
A_START_DEG = -172.0            # where lane A launches (front = -90)
LAUNCH_LEN = 48.0             # length of the tall-walled launch cradles
A_OVAL_R = 50.0                 # lane A drop / fix 1 sweep: an oval wrapped round the upper funnel
B_HELIX_R = 60.0                # lane B upper helix (nested inside lane A)
B_OUTER_R, B_INNER_R = 76.0, 48.0   # lane B switchback radii
TURN_R = 27.5                   # final banked turns into the sprint
SPRINT_X = 10.5                 # lane offset from centre in the twin sprint and finish pockets

# ---- Funnels ---------------------------------------------------------------------------------
FUNNEL_OD = 72.0
UPPER_FUNNEL_Z = (300.0, 215.0)     # rim top, bottom of drop tube
LOWER_FUNNEL_Z = (175.0, 113.0)
UPPER_FUNNEL_THROAT_DIA = 18.0
TUBE_OD = 22.8
CUP_DROP = 9.0                  # path height below the bottom of the drop tube

# ---- Frame -----------------------------------------------------------------------------------
COLUMN_ANGLES = (-60, 0, 60, 120, 180, 240)
COLUMN_R, COLUMN_D = 97.1, 5.4      # columns stand just clear of the widest track
BRACE_R, BRACE_D = 97.3, 3.6        # X-braces are wrapped onto the same cylinder
STRUT_D = 4.0
# (left column index, bottom z, top z) of every X-braced bay; column i to column i+1
BRACED_BAYS = [(1, 8, 92), (3, 8, 92), (2, 92, 176), (4, 92, 176), (1, 176, 232),
               (3, 176, 260), (4, 260, 344), (2, 260, 344)]

CR = CHANNEL_W / 2                  # floor radius
REST = CR - MARBLE_R                # marble centre sits this far below the path
DOWN = (Align.CENTER, Align.CENTER, Align.MIN)


# =============================================================================================
# PATHS
# =============================================================================================
class Path2:
    """Tangent-continuous plan curve of lines and arcs, with named marks for height knots."""

    def __init__(self, x, y):
        self.p = [np.array([[x, y]], float)]
        self.marks = {}
        self.len = 0.0

    def _add(self, q):
        q = np.asarray(q, float)
        self.len += np.linalg.norm(np.diff(np.vstack([self.p[-1][-1:], q]), axis=0), axis=1).sum()
        self.p.append(q)
        return self

    def mark(self, name):
        self.marks[name] = self.len
        return self

    def line(self, x, y):
        a = self.p[-1][-1]
        n = max(2, int(np.hypot(x - a[0], y - a[1]) / 0.5))
        return self._add(a + np.linspace(0, 1, n + 1)[1:, None] * (np.array([x, y]) - a))

    def arc(self, cx, cy, r, a0, a1):
        """Arc about (cx, cy); degrees, a1 > a0 is counter-clockwise."""
        n = max(4, int(abs(math.radians(a1 - a0)) * r / 0.5))
        t = np.radians(np.linspace(a0, a1, n + 1))
        start = np.array([cx + r * math.cos(t[0]), cy + r * math.sin(t[0])])
        assert np.linalg.norm(start - self.p[-1][-1]) < 0.05, f"arc start {start} != {self.p[-1][-1]}"
        return self._add(np.c_[cx + r * np.cos(t), cy + r * np.sin(t)][1:])

    def hermite(self, x, y, h0, h1, k0, k1):
        """Cubic blend from the current point to (x, y); headings in degrees, k = handle length."""
        a, b = self.p[-1][-1], np.array([x, y], float)
        d0 = k0 * np.array([math.cos(math.radians(h0)), math.sin(math.radians(h0))])
        d1 = k1 * np.array([math.cos(math.radians(h1)), math.sin(math.radians(h1))])
        t = np.linspace(0, 1, 241)[1:, None]
        u = 1 - t
        return self._add(u**3 * a + 3 * u * u * t * (a + d0) + 3 * u * t * t * (b - d1) + t**3 * b)


class Track:
    """A Path2 with heights, resampled at 0.5 mm, plus bank and wall heights at every sample."""

    def __init__(self, name, plan, knots, tall=(), cups=(), flat=None):
        self.name, self.marks = name, plan.marks
        xy = np.vstack(plan.p)
        xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-6]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        n = int(s[-1] / 0.5)
        self.s = np.linspace(0, s[-1], n + 1)
        xy = np.c_[np.interp(self.s, s, xy[:, 0]), np.interp(self.s, s, xy[:, 1])]
        ks = np.array([plan.marks[k] if isinstance(k, str) else k for k, _ in knots], float)
        kz = np.array([z for _, z in knots], float)
        assert np.all(np.diff(ks) > 0) and np.all(np.diff(kz) < 0), (name, ks, kz)
        self.P = np.c_[xy, PchipInterpolator(ks, kz)(self.s)]
        # frame: T forward, L left (always horizontal), U = T x L
        T = np.gradient(self.P, self.s, axis=0)
        T = gaussian_filter1d(T, 3, axis=0, mode="nearest")
        self.T = T / np.linalg.norm(T, axis=1)[:, None]
        L = np.c_[-self.T[:, 1], self.T[:, 0], np.zeros(n + 1)]
        self.L = L / np.linalg.norm(L, axis=1)[:, None]
        self.U = np.cross(self.T, self.L)
        head = np.unwrap(np.arctan2(self.T[:, 1], self.T[:, 0]))
        self.kappa = gaussian_filter1d(np.gradient(head, self.s), 8, mode="nearest")  # + = left turn
        bank = np.degrees(np.arctan(BANK_DESIGN_SPEED**2 * self.kappa / 9810))
        self.bank = gaussian_filter1d(np.clip(bank, -MAX_BANK_DEG, MAX_BANK_DEG), 16, mode="nearest")
        if flat:                                   # the transfer chute stays level across its width
            self.bank *= 1 - self._window(*flat, 40)
        self.hl = np.full(n + 1, WALL_H)
        self.hr = np.full(n + 1, WALL_H)
        for group, h in ((tall, TALL_WALL_H), (cups, CUP_WALL_H)):
            for a, b in group:
                w = self._window(a, b, 24)
                self.hl, self.hr = self.hl + w * (h - self.hl), self.hr + w * (h - self.hr)

    def _window(self, a, b, ramp):
        """1 between marks/positions a..b, smoothly 0 outside, ramping over `ramp` mm."""
        a = self.marks.get(a, a) if isinstance(a, str) else a
        b = self.marks.get(b, b) if isinstance(b, str) else b
        w = np.clip(np.minimum((self.s - a) / ramp + 1, (b - self.s) / ramp + 1), 0, 1)
        return w * w * (3 - 2 * w)

    def override_sweep(self, a, b, bank_deg, outer_h):
        """Fix 1: force bank and outer wall height on one left-hand sweep (outer = right wall)."""
        w = self._window(a, b, 28)
        self.bank = self.bank + w * (bank_deg - self.bank)
        self.hr = self.hr + w * (outer_h - self.hr)

    def i(self, s):
        s = self.marks[s] if isinstance(s, str) else s
        return int(round(np.clip(s / self.s[-1], 0, 1) * (len(self.s) - 1)))

    def at(self, s):
        return self.P[self.i(s)]

    def frame(self, i):
        """Banked left / up directions at sample i. Positive bank (left turn) lifts the right wall."""
        b = math.radians(self.bank[i])
        L = self.L[i] * math.cos(b) - self.U[i] * math.sin(b)
        U = self.U[i] * math.cos(b) + self.L[i] * math.sin(b)
        return L, U


def lip(h):
    """Wall of height h above the floor -> (angle where the round floor ends, tangent wall length)."""
    if h >= CR + 0.4:
        return math.pi / 2, h - CR
    lo, hi = 0.0, math.pi / 2
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if CR * (1 - math.cos(mid)) + 0.4 * math.sin(mid) < h else (lo, mid)
    return lo, 0.4


def build_paths():
    o = A_OVAL_R
    ox = A_HELIX_R - o                                  # oval end centres at x = +-ox
    ux, lx = UPPER_FUNNEL_Z, LOWER_FUNNEL_Z

    # ---- Lane A -------------------------------------------------------------------------------
    a0 = A_START_DEG
    sx = SPRINT_X + TURN_R                                # centre of the final banked turn
    pa = Path2(A_HELIX_R * math.cos(math.radians(a0)), A_HELIX_R * math.sin(math.radians(a0)))
    pa.mark("start").arc(0, 0, A_HELIX_R, a0, 180).mark("helix_end")
    pa.arc(-ox, 0, o, 180, 270).mark("drop0").line(ox, -o).mark("drop1")
    pa.arc(ox, 0, o, -90, 90).mark("sweep_end").line(-14, o).mark("dive")
    pa.arc(-14, o - 30, 30, 90, 232).mark("funnel")
    upper_a = Track("A_upper", pa, [
        ("start", PATH_TOP_Z), ("helix_end", 338), ("drop0", 325), ("drop1", 274),
        ("sweep_end", 246), ("dive", 229), ("funnel", lx[0] + 5)], tall=[("start", LAUNCH_LEN)])
    upper_a.override_sweep(pa.marks["drop1"] + 2, pa.marks["sweep_end"] - 22, BANK_ANGLE_DEG, OUTER_WALL_H)

    pa = Path2(-9.0, 3.3)                               # catch cup: starts 9 mm behind the throat
    pa.mark("start").line(0, 0).mark("cup")
    pa.hermite(38, -34, -20, 0, 16, 20).hermite(sx + TURN_R, 0, 0, 90, 18, 22).mark("s_end")
    pa.line(sx + TURN_R, 40).mark("turn0").arc(sx, 40, TURN_R, 0, 180).mark("turn1")
    pa.line(SPRINT_X, -48).mark("tray").line(SPRINT_X, -86).mark("end")
    z0 = lx[1] - CUP_DROP
    lower_a = Track("A_lower", pa, [
        ("start", z0 + 0.5), ("cup", z0), ("s_end", 86), ("turn0", 77), ("turn1", 57),
        ("tray", 21.5), ("end", 20.0)], tall=[("turn0", "turn1")], cups=[("start", 16)])

    # ---- Lane B (mirror sense) ----------------------------------------------------------------
    b0 = -8.0
    pb = Path2(B_HELIX_R * math.cos(math.radians(b0)), B_HELIX_R * math.sin(math.radians(b0)))
    pb.mark("start").arc(0, 0, B_HELIX_R, b0, -270).mark("helix_end").line(4, B_HELIX_R)
    pb.arc(4, B_HELIX_R - 34, 34, 90, -38).mark("funnel")
    upper_b = Track("B_upper", pb, [
        ("start", PATH_TOP_Z), (45, PATH_TOP_Z - 4.5), ("helix_end", 330), ("funnel", ux[0] + 5)],
        tall=[("start", LAUNCH_LEN)])

    r, q = B_OUTER_R, 31.0
    hx = 45.0
    pb = Path2(-9.0, 0)
    pb.mark("start").line(0, 0).mark("cup").line(hx, 0)
    pb.arc(hx, -q, q, 90, -90).mark("chute0").line(-hx, -2 * q).mark("chute1")
    pb.arc(-hx, -q, q, -90, -180).line(-r, 0).mark("left")
    pb.arc(0, 0, r, 180, -30).mark("pin1")
    rh = (B_OUTER_R - B_INNER_R) / 2
    rm = B_INNER_R + rh
    c = math.radians(-30)
    pb.arc(rm * math.cos(c), rm * math.sin(c), rh, -30, -210).mark("pin1e")
    pb.arc(0, 0, B_INNER_R, -30, 205).mark("pin2")
    c = math.radians(205)
    pb.arc(rm * math.cos(c), rm * math.sin(c), rh, 205 - 180, 205 - 360).mark("pin2e")
    pb.arc(0, 0, r, 205, 180).mark("left2")
    pb.hermite(-sx - TURN_R, 40, 90, 90, 14, 14).mark("turn0").arc(-sx, 40, TURN_R, 180, 0).mark("turn1")
    pb.line(-SPRINT_X, -48).mark("tray").line(-SPRINT_X, -86).mark("end")
    z0 = ux[1] - CUP_DROP
    m = pb.marks
    grade = math.tan(math.radians(TRANSFER_SLOPE_DEG))
    chute = [(k, z0 - grade * (m[k] - m["start"])) for k in ("start", "cup", "chute0", "chute1")]
    lower_b = Track("B_lower", pb, chute + [
        ("pin1", 160), ("pin1e", 153), ("pin2", 112), ("pin2e", 104), ("left2", 97), ("turn0", 84),
        ("turn1", 57), ("tray", 21.5), ("end", 20.0)],
        tall=[("pin1", "pin1e"), ("pin2", "pin2e"), ("turn0", "turn1")], cups=[("start", 16)],
        flat=("start", "chute1"))
    return dict(A_upper=upper_a, A_lower=lower_a, B_upper=upper_b, B_lower=lower_b)


# =============================================================================================
# SOLIDS
# =============================================================================================
def _arc_pt(P, L, U, r, a):
    """Point at angle a from straight-down (positive = left) on radius r about the path."""
    return P + L * r * math.sin(a) - U * r * math.cos(a)


def _profile(tr, i, closed=False, headroom=None):
    """U section at sample i. closed: solid D shape (end caps). headroom: marble corridor cutter."""
    P = tr.P[i]
    L, U = tr.frame(i)
    v = lambda q: Vector(*q)
    if headroom is not None:
        r = CR
        pts = [_arc_pt(P, L, U, r, a) for a in (-math.pi / 2, 0, math.pi / 2)]
        up = [pts[2] + U * headroom, pts[0] + U * headroom]
        return Wire([Edge.make_three_point_arc(*map(v, pts)), Edge.make_line(v(pts[2]), v(up[0])),
                     Edge.make_line(v(up[0]), v(up[1])), Edge.make_line(v(up[1]), v(pts[0]))])
    (al, ll), (ar, lr) = lip(tr.hl[i]), lip(tr.hr[i])
    ro = CR + WALL_T

    def ends(r, a, ln):
        e = _arc_pt(P, L, U, r, a)
        tangent = L * math.cos(a) + U * math.sin(a) if a > 0 else -L * math.cos(a) - U * math.sin(a)
        return e, e + tangent * ln
    oL, oLt = ends(ro, al, ll)
    oR, oRt = ends(ro, -ar, lr)
    mid = (al - ar) / 2
    o_mid = _arc_pt(P, L, U, ro, mid)
    edges = [Edge.make_line(v(oRt), v(oR)), Edge.make_three_point_arc(v(oR), v(o_mid), v(oL)),
             Edge.make_line(v(oL), v(oLt))]
    if closed:
        return Wire(edges + [Edge.make_line(v(oLt), v(oRt))])
    iL, iLt = ends(CR, al, ll)
    iR, iRt = ends(CR, -ar, lr)
    edges += [Edge.make_line(v(oLt), v(iLt)), Edge.make_line(v(iLt), v(iL)),
              Edge.make_three_point_arc(v(iL), v(_arc_pt(P, L, U, CR, mid)), v(iR)),
              Edge.make_line(v(iR), v(iRt)), Edge.make_line(v(iRt), v(oRt))]
    return Wire(edges)


def _stations(tr, a, b):
    """Sample indices from a to b, denser where the track bends, banks or changes wall height.

    Spacing changes gradually: a sudden 2.5 -> 9 mm jump after a hairpin makes the loft ripple.
    """
    i0, i1 = tr.i(a), tr.i(b)
    rate = lambda q: np.abs(np.gradient(q, tr.s, axis=0))
    bend = gaussian_filter1d(np.linalg.norm(rate(tr.T), axis=1), 6, mode="nearest")
    change = np.maximum.reduce([bend / 0.15, rate(tr.bank) / 3.0, rate(tr.hl) / 0.8, rate(tr.hr) / 0.8])
    step = np.clip(1 / np.maximum(change, 1e-4), 1.5, 7.0)
    step = minimum_filter1d(step, 31, mode="nearest")
    density = gaussian_filter1d(1 / step, 24, mode="nearest")[i0:i1 + 1]
    cum = np.r_[0, np.cumsum((density[1:] + density[:-1]) / 2 * 0.5)]
    n = max(2, int(math.ceil(cum[-1])))
    idx = i0 + np.rint(np.interp(np.linspace(0, cum[-1], n + 1), cum, np.arange(len(cum)))).astype(int)
    return [int(i) for i in idx]


def channel(tr, a=0.0, b=None, per_seg=10):
    """U-channel solid along tr between a and b.

    One loft through 100+ sections overshoots between them, so loft short runs, drop the internal end
    faces and sew the skins into a single solid (fusing the runs would leave coincident faces).
    """
    st = _stations(tr, a, tr.s[-1] if b is None else b)
    cuts = list(range(0, len(st) - 1, per_seg))
    if len(cuts) > 1 and len(st) - 1 - cuts[-1] < 5:
        cuts.pop()
    cuts.append(len(st) - 1)
    skin, caps = [], []
    for c0, c1 in zip(cuts, cuts[1:]):
        for f in Solid.loft([_profile(tr, i) for i in st[c0:c1 + 1]]).faces():
            (caps if len(f.edges()) == 8 else skin).append(f)
    mid = [Vector(*tr.P[st[0]]), Vector(*tr.P[st[-1]])]
    ends = [min(caps, key=lambda f: (f.center() - m).length) for m in mid]
    solid = Solid(Shell(skin + ends))
    return solid if solid.volume > 0 else Solid(Shell([-f for f in skin + ends]))


def corridor(tr, a, b, headroom=14.0):
    """The volume a marble needs, used to notch funnel rims and cut the finish pockets."""
    return Solid.loft([_profile(tr, i, headroom=headroom) for i in _stations(tr, a, b)])


def end_cap(tr):
    """Closed back wall behind the first section of a track."""
    f = make_face(_profile(tr, 0, closed=True).edges()).faces()[0]
    return Solid.extrude(f, Vector(*(-tr.T[0] * WALL_T)))


def funnel(z_top, z_bot, throat_d):
    """(shell, void): bowl with an upright rim, 35 deg cone, rolled throat and a drop tube."""
    ri = FUNNEL_OD / 2 - WALL_T
    rt = throat_d / 2
    roll = 4.0                                          # roll-over radius into the throat
    bowl = 11.0                                         # radius between rim wall and cone
    ang = math.radians(35)
    z1 = z_top - 15.0                                   # bottom of the upright rim wall
    # bowl arc: centre (ri - bowl, z1), from angle 0 down to the cone tangent
    arc = [(ri - bowl + bowl * math.cos(t), z1 + bowl * math.sin(t))
           for t in np.linspace(0, -(math.pi / 2 - ang), 9)]
    r_end = rt + roll - roll * math.sin(ang)            # cone ends where the roll-over starts
    z_end = arc[-1][1] - (arc[-1][0] - r_end) * math.tan(ang)
    zc = z_end - roll * math.cos(ang)
    rollo = [(rt + roll - roll * math.sin(t), zc + roll * math.cos(t))
             for t in np.linspace(ang, math.pi / 2, 7)]

    def spin(path, close):
        wire = [Edge.make_line(a, b) if len(seg) == 2 else None
                for seg in path for a, b in [((seg[0][0], 0, seg[0][1]), (seg[-1][0], 0, seg[-1][1]))]]
        edges = []
        for seg, e in zip(path, wire):
            if e is None:
                m_ = seg[len(seg) // 2]
                e = Edge.make_three_point_arc((seg[0][0], 0, seg[0][1]), (m_[0], 0, m_[1]),
                                              (seg[-1][0], 0, seg[-1][1]))
            edges.append(e)
        pts = [(path[-1][-1][0], 0, path[-1][-1][1])] + close + [(path[0][0][0], 0, path[0][0][1])]
        edges += [Edge.make_line(a, b) for a, b in zip(pts, pts[1:])]
        return revolve(make_face(edges), Axis.Z).solid()

    inner = [[(ri, z_top), arc[0]], arc, [arc[-1], rollo[0]], rollo, [rollo[-1], (rt, z_bot)]]
    void = spin([[(ri, z_top + 20), arc[0]]] + inner[1:-1] + [[rollo[-1], (rt, z_bot - 1)]],
                [(0, 0, z_bot - 1), (0, 0, z_top + 20)])
    # outer skin: same cone offset by WALL_T down to the tube (independent of the throat bore)
    ro, rto, t = FUNNEL_OD / 2, TUBE_OD / 2, WALL_T
    arco = [(ri - bowl + (bowl + t) * math.cos(a), z1 + (bowl + t) * math.sin(a))
            for a in np.linspace(0, -(math.pi / 2 - ang), 9)]
    zo = arco[-1][1] - (arco[-1][0] - rto) * math.tan(ang)
    body = spin([[(ro, z_top), arco[0]], arco, [arco[-1], (rto, zo)], [(rto, zo), (rto, z_bot)]],
                [(0, 0, z_bot), (0, 0, z_top)])
    return (body - void).solid(), void, rollo[-1][1]


def rod(p, q, d):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return Solid.make_cylinder(d / 2, float(np.linalg.norm(q - p)),
                               Plane(origin=tuple(p), z_dir=tuple(q - p)))


def polar(r, deg, z):
    return np.array([r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)), z])


def brace_bay(a0, a1, z0, z1):
    """X-brace wrapped on the column cylinder, so it stays outside every track.

    Four legs run from the columns to a round boss at the crossing. Legs never touch each other,
    only the boss: two crossing swept legs are near-tangent there and break the boolean kernel.
    """
    da = math.radians(a1 - a0)
    half = 0.5 * math.hypot(BRACE_R * da, z1 - z0)
    legs = []
    for ea, ez in ((a0, z0), (a1, z0), (a0, z1), (a1, z1)):
        ws = []
        for f in np.linspace(0, 1 - 3.9 / half, 4):
            p = polar(BRACE_R, ea + ((a0 + a1) / 2 - ea) * f, ez + ((z0 + z1) / 2 - ez) * f)
            sa = math.radians((a0 + a1) / 2 - ea)
            t = np.array([-p[1] * sa, p[0] * sa, (z0 + z1) / 2 - ez])
            ws.append(Wire.make_circle(BRACE_D / 2, Plane(origin=tuple(p), z_dir=tuple(t),
                                                          x_dir=tuple(p * [1, 1, 0] / BRACE_R))))
        legs.append(Solid.loft(ws))
    mid = (a0 + a1) / 2
    return legs + [rod(polar(BRACE_R - 2.1, mid, (z0 + z1) / 2), polar(BRACE_R + 2.1, mid, (z0 + z1) / 2), 11.0)]


# =============================================================================================
# SUPPORT STRUT ROUTER - finds short, steep struts that never enter a marble corridor
# =============================================================================================
class Router:
    def __init__(self, tracks):
        idx = {k: np.arange(0, len(t.s), 4) for k, t in tracks.items()}
        self.P = np.vstack([t.P[idx[k]] for k, t in tracks.items()])
        F = [[t.frame(i) for i in idx[k]] for k, t in tracks.items()]
        self.L = np.array([f[0] for g in F for f in g])
        self.U = np.array([f[1] for g in F for f in g])
        self.T = np.vstack([t.T[idx[k]] for k, t in tracks.items()])

    def clear(self, p, q, d):
        """True if a rod p-q of diameter d stays out of every channel interior and funnel bowl."""
        n = max(3, int(np.linalg.norm(q - p) / 1.5))
        X = p + np.linspace(0, 1, n + 1)[:, None] * (q - p)
        D = X[:, None, :] - self.P[None]
        u = np.abs(np.einsum("ijk,jk->ij", D, self.L))
        w = np.einsum("ijk,jk->ij", D, self.U)
        t = np.abs(np.einsum("ijk,jk->ij", D, self.T))
        if np.any((u < CR + d / 2 + 0.3) & (t < 4) & (w > -CR - 1.5) & (w < 9 + d / 2)):
            return False
        rr = np.hypot(X[:, 0], X[:, 1])
        for top, bot in (UPPER_FUNNEL_Z, LOWER_FUNNEL_Z):
            if np.any((rr < FUNNEL_OD / 2 - 1.4) & (X[:, 2] > top - 30) & (X[:, 2] < top + 16)):
                return False
            if np.any((rr < TUBE_OD / 2 - 1.2) & (X[:, 2] > bot - 1) & (X[:, 2] < top)):
                return False
        return True

    def route(self, target, d=STRUT_D):
        """Shortest clear strut from a column up to target, 20-65 deg from horizontal."""
        best = None
        for a in COLUMN_ANGLES:
            foot = polar(COLUMN_R, a, 0)
            run = np.hypot(*(target[:2] - foot[:2]))
            for deg in range(20, 66, 5):
                foot[2] = target[2] - run * math.tan(math.radians(deg))
                if foot[2] < BASE_H:
                    continue
                length = np.linalg.norm(target - foot)
                if length < 95 and (best is None or length < best[0]) and self.clear(foot.copy(), target, d):
                    best = (length, foot.copy())
        return None if best is None else best[1]


def build_supports(tracks):
    """Lugs where a track passes a column, routed struts under the longer free spans and funnels."""
    R = Router(tracks)
    rods, missed = [], []

    def add(target, label):
        foot = R.route(target)
        (missed.append(label) if foot is None else rods.append(rod(foot, target, STRUT_D)))
        return foot is not None

    for name, tr in tracks.items():
        held = []                                       # positions along the track that are supported
        for a in COLUMN_ANGLES:
            c = polar(COLUMN_R, a, 0)[:2]
            d = np.hypot(*(tr.P[:, :2] - c).T)
            for i in range(1, len(d) - 1):
                if d[i] < 26 and d[i] <= d[i - 1] and d[i] < d[i + 1]:
                    L, U = tr.frame(i)
                    side = math.copysign(1, np.dot(L[:2], c - tr.P[i, :2]))
                    q = tr.P[i] + side * L * (CR - 0.75) - U * (CR - 0.9)
                    rods.append(rod((*c, q[2]), q, STRUT_D))
                    held.append(tr.s[i])
        last = -1e9
        for i in range(0, len(tr.s), 20):
            s, P = tr.s[i], tr.P[i]
            near = [h for h in held if abs(h - s) < 45]
            if near or np.hypot(P[0], P[1]) < 30:      # lugged, or carried by a funnel tube
                last = max(last, s)
            elif s - last >= 55 and P[2] > 34 and not (abs(P[0]) < 12 and P[2] < 58):
                if add(P - tr.frame(i)[1] * (CR + WALL_T - 0.5), f"{name}@{s:.0f}"):
                    last = s
    for top, _ in (UPPER_FUNNEL_Z, LOWER_FUNNEL_Z):
        for a in COLUMN_ANGLES[::2]:
            add(polar(FUNNEL_OD / 2 - 1.0, a, top - 14), f"funnel{top:.0f}@{a}")
    return rods, missed


# =============================================================================================
# BASE, TRAY, CROWN
# =============================================================================================
def build_base():
    b = Pos(0, 0, 0) * Cylinder(BASE_D / 2, BASE_H, align=DOWN)
    b = chamfer(b.edges().group_by(Axis.Z)[-1], 3.0)
    return chamfer(b.edges().group_by(Axis.Z)[0], 1.0).solid()


def build_tray(la, lb):
    """Finish collector: low side rails so parked marbles show, tall bumper at the front."""
    env = Cylinder(98.5, 60, align=DOWN)
    w = 2 * (SPRINT_X + CR + 3.0)
    tray = Pos(0, -70.5, BASE_H - 1) * Box(w, 49, 10.5, align=DOWN)
    tray += Pos(0, -95.5, BASE_H - 1) * Box(w, 7, 17, align=DOWN)
    tray = (tray & env).solid()
    return (tray - corridor(la, la.marks["tray"] - 6, "end") - corridor(lb, lb.marks["tray"] - 6, "end")).solid()


def build_fin(la):
    """Blade between the twin sprint lanes: carries them, and the spine post up to the lower cup."""
    ys = np.linspace(38, -50, 23)
    i0, i1 = la.i("turn1"), la.i("tray")
    seg = la.P[i0:i1 + 1]
    top = [(y, float(np.interp(-y, -seg[:, 1], seg[:, 2])) + 2.5) for y in ys]
    poly = [(y, 0, z) for y, z in top] + [(-50, 0, BASE_H - 1), (38, 0, BASE_H - 1)]
    pts = [(-0.0, y, z) for y, _, z in poly]
    f = make_face(Wire.make_polygon([Vector(*p) for p in pts], close=True).edges()).faces()[0]
    fin = Solid.extrude(Pos(-2.4, 0, 0) * f, Vector(4.8, 0, 0))
    hole = Pos(0, 16, 19) * Rot(0, 90, 0) * Cylinder(8.5, 20)
    hole2 = Pos(0, -7, 16.5) * Rot(0, 90, 0) * Cylinder(5, 20)
    return (fin - hole - hole2).solid()


def build_crown():
    """Ring beam, hub and spokes that tie the column heads together above the launch cradles."""
    ring = Pos(0, 0, CROWN_Z) * (Cylinder(99.5, TOWER_H - CROWN_Z, align=DOWN)
                                 - Cylinder(94.4, TOWER_H - CROWN_Z, align=DOWN))
    ring = chamfer(ring.edges().group_by(Axis.Z)[-1], 1.2)
    hub = Pos(0, 0, 394.5) * (Cylinder(17, 5, align=DOWN) - Cylinder(11.5, 5, align=DOWN))
    parts = [ring.solid(), hub.solid()]
    for a in COLUMN_ANGLES:
        parts.append((Rot(0, 0, a + 30) * Pos(55.5, 0, 395) * Box(81, 4.2, 4, align=DOWN)).solid())
    return parts


# =============================================================================================
# ASSEMBLY
# =============================================================================================
def build():
    """Returns tracks, {group: solids}, unrouted strut labels and the height of the lower funnel's throat."""
    tr = build_paths()
    au, al, bu, bl = (tr[k] for k in ("A_upper", "A_lower", "B_upper", "B_lower"))
    uf, uvoid, _ = funnel(*UPPER_FUNNEL_Z, UPPER_FUNNEL_THROAT_DIA)
    lf, lvoid, throat_z = funnel(*LOWER_FUNNEL_Z, LOWER_FUNNEL_THROAT_DIA)

    # Entry ramps: notch the rim with the marble corridor, trim the ramp flush with the bowl.
    uf = (uf - corridor(bu, bu.s[-1] - 34, bu.s[-1])).solid()
    lf = (lf - corridor(au, au.s[-1] - 34, au.s[-1])).solid()
    lanes = [uf, lf]
    for t, void in ((au, lvoid), (bu, uvoid)):
        lanes += [(channel(t) - void).solids().sort_by(lambda s: s.volume)[-1], end_cap(t)]
    for t in (al, bl):
        lanes += [channel(t, 0, t.marks["tray"]), end_cap(t)]

    frame = [build_base(), build_tray(al, bl), build_fin(al)]
    spine_z = float(al.at("cup")[2]) - CR - 0.8
    frame.append(Solid.make_cylinder(2.3, spine_z - 30, Plane((0, 0, 30))))
    frame += build_crown()
    for a in COLUMN_ANGLES:
        x, y, _ = polar(COLUMN_R, a, 0)
        frame.append(Solid.make_cylinder(COLUMN_D / 2, TOWER_H - 3 - 4, Plane((x, y, 4))))
    braces = []
    for c, z0, z1 in BRACED_BAYS:
        a0, a1 = COLUMN_ANGLES[c], COLUMN_ANGLES[(c + 1) % 6]
        a1 += 360 if a1 < a0 else 0
        braces += brace_bay(a0, a1, z0, z1)
    struts, missed = build_supports(tr)
    return tr, dict(frame=frame, braces=braces, lanes=lanes, struts=struts), missed, throat_z


def fuse(solids, label, t0):
    """Union that refuses to continue on a silently broken boolean."""
    bad = [i for i, s in enumerate(solids) if not s.is_valid or s.volume <= 0]
    assert not bad, f"{label}: invalid input solids {bad}"
    r = solids[0].fuse(*solids[1:])
    out = r.solids()
    print(f"  {label}: {len(solids)} parts -> {len(out)} solid(s), {sum(s.volume for s in out)/1000:.1f} cm3"
          f" at {time.time()-t0:.1f}s", flush=True)
    assert r.is_valid and sum(s.volume for s in out) > 0.9 * sum(s.volume for s in solids), f"{label}: bad union"
    return out


def mesh_union(solids, tol=0.05, ang=0.15):
    """Watertight mesh of the union, from per-part tessellations.

    OCC mis-triangulates a few trimmed track faces of the fused tower (the mesh comes out open and 25%
    too big although the solid is valid). The untrimmed parts mesh cleanly, so union those instead;
    write_reports() checks the result against the volume of the STEP solid.
    """
    ms = []
    for k, p in enumerate(solids):
        v, f = p.tessellate(tol, ang)
        v, f = np.array([tuple(q) for q in v]), np.array(f)
        _, first, weld = np.unique(v.round(5), axis=0, return_index=True, return_inverse=True)
        f = weld.reshape(-1)[f]                         # weld the per-face vertex copies
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        m = manifold3d.Manifold(manifold3d.Mesh64(v[first], f.astype(np.uint64)))
        assert m.status() == manifold3d.Error.NoError and m.volume() > 0, f"part {k}: {m.status()}"
        assert abs(m.volume() / p.volume - 1) < 0.03, f"part {k}: mesh {m.volume():.0f} vs {p.volume:.0f}"
        ms.append(m)
    u = manifold3d.Manifold.batch_boolean(ms, manifold3d.OpType.Add).simplify(0.002).to_mesh64()
    return trimesh.Trimesh(u.vert_properties[:, :3], u.tri_verts, process=False)


def check_paths(tr):
    """Every pair of stacked tracks needs headroom: report the tightest vertical gap."""
    worst = (1e9, "")
    items = [(k, t.P[::8], t.s[::8]) for k, t in tr.items()]
    for a in range(len(items)):
        for b in range(a, len(items)):
            (na, Pa, sa), (nb, Pb, sb) = items[a], items[b]
            d = np.hypot(Pa[:, None, 0] - Pb[None, :, 0], Pa[:, None, 1] - Pb[None, :, 1])
            dz = np.abs(Pa[:, None, 2] - Pb[None, :, 2])
            near = d < 2 * (CR + WALL_T)
            if a == b:
                near &= np.abs(sa[:, None] - sb[None]) > 60
            elif {na, nb} == {"A_lower", "B_lower"}:    # the twin sprint lanes run side by side
                near &= ~((Pa[:, None, 2] < 75) & (Pb[None, :, 2] < 75))
            if near.any():
                g = np.where(near, dz, 1e9)
                i, j = np.unravel_index(g.argmin(), g.shape)
                if g[i, j] < worst[0]:
                    worst = (float(g[i, j]), f"{na}{Pa[i].round(0)} / {nb}{Pb[j].round(0)}")
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="override a parameter")
    ap.add_argument("--paths-only", action="store_true")
    args = ap.parse_args()
    for kv in args.set:
        k, v = kv.split("=")
        assert k in globals(), k
        globals()[k] = float(v)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.paths_only:
        tr = build_paths()
        print("tightest stacked gap:", check_paths(tr))
        for t in tr.values():
            print(t.name, f"len {t.s[-1]:.0f}  max r {np.hypot(t.P[:,0], t.P[:,1]).max():.1f}"
                  f"  min turn r {1/np.abs(t.kappa).max():.1f}  {({k: [round(float(c)) for c in t.at(k)] for k in t.marks})}")
        return

    tr, g, missed, throat_z = build()
    print(f"parts built at {time.time()-t0:.1f}s; tightest stacked gap {check_paths(tr)}; unrouted struts {missed}")
    frame = fuse(fuse(g["frame"], "frame", t0) + g["braces"], "frame + braces", t0)
    lanes = fuse(g["lanes"], "lanes + funnels", t0)
    solids = fuse(frame + lanes + g["struts"], "tower", t0)
    assert len(solids) == 1, f"tower is in {len(solids)} pieces"
    tower = solids[0]
    stl = args.out / "tower_rev2.stl"
    mesh_union([s for group in g.values() for s in group]).export(stl)
    export_step(tower, str(args.out / "tower_rev2.step"))
    print(f"exported at {time.time()-t0:.1f}s")
    write_reports(args.out, tower, stl, tr, throat_z, t0)


def write_reports(out, tower, stl, tr, throat_z, t0):
    mesh = trimesh.load(stl, force="mesh")
    au, al, bu, bl = (tr[k] for k in ("A_upper", "A_lower", "B_upper", "B_lower"))
    # Three marbles queue per lane, 14 mm apart; lead marbles first, lanes alternating A, B, A, B...
    # 2 mm above the resting height = REST below the path, plus 2.
    spawns = [[round(float(c), 3) for c in t.at(s) + [0, 0, 2.0 - REST]]
              for s in (38, 24, 10) for t in (au, bu)]
    _, dist, _ = trimesh.proximity.closest_point(mesh, np.array(spawns))
    # Nothing may intrude into a channel: the path must stay CR from the nearest surface everywhere
    # except the last 10 mm at each end, where it meets an end cap, the bumper or a funnel mouth.
    clear = {}
    for t in tr.values():
        line = t.P[t.i(10):t.i(t.s[-1] - 10)][::6]
        clear[t.name] = round(float(trimesh.proximity.closest_point(mesh, line)[1].min()), 3)

    flat = lambda p: [round(float(c), 1) for c in p]
    mid = 0.5 * (au.marks["drop1"] + au.marks["sweep_end"])
    chute = 0.5 * (bl.marks["chute0"] + bl.marks["chute1"])
    meta = dict(
        marble_radius_mm=MARBLE_R, spawns=spawns, spawn_lanes=["A", "B"] * 3,
        finish_zone=dict(x_min=-19.0, x_max=19.0, y_min=-93.0, y_max=-50.0, z_min=10.0, z_max=30.0),
        flaw_zones=dict(
            flaw_1_derailment=dict(
                lane="A", position=flat(au.at(mid)), parameters=["BANK_ANGLE_DEG", "OUTER_WALL_H"],
                values=[BANK_ANGLE_DEG, OUTER_WALL_H], start=flat(au.at("drop1")), end=flat(au.at("sweep_end")),
                description="Fixed in Rev 2: sweep after the steep drop is banked, with an outer wall above marble centre height"),
            flaw_2_stall=dict(
                lane="B", position=flat(bl.at(chute)), parameters=["TRANSFER_SLOPE_DEG"],
                values=[TRANSFER_SLOPE_DEG], start=flat(bl.at("cup")), end=flat(bl.at("chute1")),
                description="Fixed in Rev 2: transfer chute slope is well above the ~1.4 deg rolling-resistance angle"),
            flaw_3_jam=dict(
                lane="A", position=[0.0, 0.0, round(throat_z, 1)], parameters=["LOWER_FUNNEL_THROAT_DIA"],
                values=[LOWER_FUNNEL_THROAT_DIA],
                description="Open in Rev 2: lower funnel bore is narrower than the 12.0 mm marble")),
        rev2=dict(parameters={k: globals()[k] for k in REV1_VALUES}, rev1_parameters=REV1_VALUES,
                  fixed=["flaw_1_derailment", "flaw_2_stall"], open=["flaw_3_jam"]))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    lo, hi = mesh.bounds
    report = dict(
        size_mm=[round(float(v), 3) for v in hi - lo], min_z_mm=round(float(lo[2]), 4),
        max_radius_mm=round(float(np.hypot(*mesh.vertices[:, :2].T).max()), 3),
        height_mm=round(float(hi[2] - lo[2]), 3), volume_cm3=round(tower.volume / 1000, 2),
        mesh_volume_cm3=round(float(mesh.volume) / 1000, 2),
        watertight=bool(mesh.is_watertight), winding_consistent=bool(mesh.is_winding_consistent),
        is_valid=bool(tower.is_valid), solids=len(tower.solids()),
        mesh_bodies=int(mesh.body_count), triangle_count=int(len(mesh.faces)),
        spawn_distance_mm=[round(float(d), 3) for d in dist],
        min_path_to_mesh_mm=clear, build_seconds=round(time.time() - t0, 1))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(json.dumps(meta["flaw_zones"], indent=1))

    assert abs(report["mesh_volume_cm3"] / report["volume_cm3"] - 1) < 0.01, "STL and STEP disagree"
    assert min(clear.values()) > CR - 0.25, f"something intrudes into a channel: {clear}"
    assert report["watertight"] and report["is_valid"] and report["solids"] == 1 == report["mesh_bodies"]
    assert abs(report["min_z_mm"]) < 1e-3 and report["max_radius_mm"] <= 100.5 and 390 <= report["height_mm"] <= 405
    assert dist.min() >= 6.5, "a spawn point touches the tower"


if __name__ == "__main__":
    main()
