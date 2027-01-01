"""Reference CAD for three printable parts. Run: .venv/Scripts/python cad/build.py  (units: mm)"""
import json, math
from pathlib import Path
from build123d import *
import trimesh
OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
DOWN = (Align.CENTER, Align.CENTER, Align.MIN)
report = {}

def at(x, y, z, s): return Pos(x, y, z) * s
def one(s, name):
    sol = s.solids(); assert len(sol) == 1, f"{name}: {len(sol)} solids"
    return sol[0]
def clash(a, b):
    r = a & b
    if r is None: return 0.0
    return r.volume if hasattr(r, "volume") else sum(x.volume for x in r)
def save(name, s, pose=False):
    export_stl(s, str(OUT / f"{name}.stl"), tolerance=0.02, angular_tolerance=0.15)
    if pose: return
    export_step(s, str(OUT / f"{name}.step"))
    m = trimesh.load(OUT / f"{name}.stl"); b = s.bounding_box()
    assert m.is_watertight and s.is_valid, name
    assert abs(b.min.Z) < 1e-3, f"{name} not on bed: {b.min.Z}"
    report[name] = dict(size=[round(v, 2) for v in b.size], volume_cm3=round(s.volume / 1000, 3),
                        solids=len(s.solids()), watertight=True)

# 1 ---- FIT GAUGE
PIN, CLR = 10.0, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
g = at(0, 0, 0, Box(104, 28, 10, align=DOWN))
g = fillet(g.edges().filter_by(Axis.Z), 4)
g = chamfer(g.edges().group_by(Axis.Z)[-1] + g.edges().group_by(Axis.Z)[0], 0.8)
for i, c in enumerate(CLR):
    x = (i - 2.5) * 16
    g -= at(x, 4, -1, Cylinder((PIN + c) / 2, 12, align=DOWN))
    g -= at(x, 4, 9.4, Cone((PIN + c) / 2, (PIN + c) / 2 + 0.7, 0.7, align=DOWN))
    g -= Pos(x, -8, 9.4) * extrude(Text(f"{c:.1f}", 6, font="Arial", font_style=FontStyle.BOLD), 1)
g = one(g, "gauge")
knob = extrude(RegularPolygon(9, 6), 6)
pin = knob + at(0, 0, 6, Cylinder(PIN / 2, 16, align=DOWN))
pin = one(chamfer(pin.edges().group_by(Axis.Z)[-1], 0.8), "pin")
save("fit_gauge_block", g); save("fit_gauge_pin", pin)
save("pose_gauge_pin", at(8, 4, 24, Rot(180, 0, 0) * pin), True)

# 2 ---- ESP32 ENCLOSURE (board dimensions vary: measure yours first)
IL, IW, IH, W, FL = 60, 48, 22, 2.0, 2.4     # inner length/width/height, wall, floor
BL, BW, HX, HY, SO = 51.5, 28.3, 47.0, 23.5, 4.0
POST, LIPC, LID = 4.0, 0.25, 2.4
bx = -IL / 2 + 1.5 + BL / 2                 # 1.5 gap to USB wall: keeps standoffs clear of it (tangent = non-manifold)
def rbox(l, w, h, r): return extrude(RectangleRounded(l, w, r), h)
posts = [(sx * (IL / 2 - 3), sy * (IW / 2 - 3)) for sx in (1, -1) for sy in (1, -1)]
base = rbox(IL + 2 * W, IW + 2 * W, FL + IH, 5) - at(0, 0, FL, rbox(IL, IW, IH + 1, 3))
base = chamfer(base.edges().group_by(Axis.Z)[0], 0.8)
env = rbox(IL + 2 * W, IW + 2 * W, FL + IH, 5)
for x, y in posts: base += at(x, y, FL - 0.5, Cylinder(POST, IH + 0.5, align=DOWN)) & env
for x, y in posts: base -= at(x, y, FL + IH - 7, Cylinder(2.0, 8, align=DOWN))
for sx in (1, -1):
    for sy in (1, -1):
        x, y = bx + sx * HX / 2, sy * HY / 2
        base += at(x, y, FL - 0.5, Cylinder(2.5, SO + 0.5, align=DOWN))
        base -= at(x, y, FL + 0.6, Cylinder(1.1, SO, align=DOWN))
usb = Pos(-IL / 2 - W / 2, 0, FL + SO + 1.6 + 1.6) * Rot(0, 90, 0) * extrude(RectangleRounded(8, 13, 2), 3, both=True)
base = one(base - usb, "base")
lid = chamfer(rbox(IL + 2 * W, IW + 2 * W, LID, 5).edges().group_by(Axis.Z)[0], 0.8)  # printed top face down
lip = rbox(IL - 2 * LIPC, IW - 2 * LIPC, 2.5, 2.75) - rbox(IL - 2 * LIPC - 3.2, IW - 2 * LIPC - 3.2, 2.5, 1.5)
for x, y in posts: lip -= at(x, y, -1, Cylinder(POST + 0.3, 5, align=DOWN))
lid = lid + Pos(0, 0, LID) * lip
for x, y in posts:
    lid -= at(x, y, -1, Cylinder(1.7, 9, align=DOWN))
    lid -= at(x, y, 0, Cone(3.2, 1.7, 1.5, align=DOWN))
for i in range(7): lid -= Pos((i - 3) * 5, 0, -1) * extrude(SlotOverall(22, 2.2, rotation=90), 9)
lid = one(lid, "lid")
save("enclosure_base", base); save("enclosure_lid", lid)
lid_on = Pos(0, 0, FL + IH + LID) * Rot(180, 0, 0) * lid
board = at(bx, 0, FL + SO, Box(BL, BW, 1.6 + 8, align=DOWN))
report["enclosure_checks"] = dict(lid_base_overlap_mm3=round(clash(lid_on, base), 4),
    board_envelope_base_overlap_mm3=round(clash(board, base), 4), board_envelope_lid_overlap_mm3=round(clash(board, lid_on), 4))
save("pose_enclosure_lid_lifted", Pos(0, 0, 26) * lid_on, True); save("pose_enclosure_lid_closed", lid_on, True)

# 3 ---- PRINT-IN-PLACE HINGED SD CASE
L, D, H, R, GAP = 92.0, 46.0, 10.0, 4.0, 0.5
AX, KN = 0.4, 5                              # axial gap between knuckles, knuckle count
SPAN = 70.0; kw = (SPAN - AX * (KN - 1)) / KN
CB, CT, CH = 2.6, 0.6, 2.0                   # cone pin base/tip radius, height
def leaf(s):                                 # s=-1 left leaf, +1 right leaf; hinge axis along Y at x=0,z=H
    b = Pos(s * (R + GAP + D / 2), 0, 0) * rbox(D, L, H, 4)
    b = chamfer(b.edges().group_by(Axis.Z)[0], 0.8)
    xo = s * (R + GAP + 3 + 32.8 / 2)
    for i in (-1, 0, 1):
        b -= Pos(xo, i * 28, H - 6.8) * rbox(32.8, 24.8, 8, 1)
        b -= Pos(s * (R + GAP + 3 + 32.8), i * 28, H - 6.8) * extrude(Circle(7), 8)
    for y in (-1, 1): b -= at(s * (R + GAP + D - 5.5), y * 14, H - 2.3, Cylinder(3.1, 4, align=DOWN))
    return b
def knuckle(s, y0):
    t = R / math.sqrt(2); xw = s * (R + GAP + 1)
    pts = [(-s * t, H - t), (xw, 0), (xw, H), (0, H)]
    poly = Polygon(*(pts if s > 0 else pts[::-1]), align=None)   # keep winding CCW so both extrude the same way
    prof = Pos(0, H) * Circle(R) + poly
    return Pos(0, y0 + kw, 0) * Rot(90, 0, 0) * extrude(prof, kw)
def cone(y, grow, direction):                # cone along +/-Y starting at y
    h = CH + (0.45 if grow else 0); rb = CB + grow; rt = CT + grow
    c = Cone(rb, rt, h, align=DOWN)
    return Pos(0, y, H) * Rot(-90 * direction, 0, 0) * c
A, B = leaf(-1), leaf(1)
for i in range(KN):
    y0 = -SPAN / 2 + i * (kw + AX)
    k = knuckle(-1 if i % 2 == 0 else 1, y0)
    if i % 2 == 0: A += k
    else: B += k
for i in range(1, KN, 2):                    # right-leaf knuckles carry cones, left-leaf ones carry sockets
    y0 = -SPAN / 2 + i * (kw + AX); y1 = y0 + kw
    B += cone(y0 + 0.01, 0, -1) + cone(y1 - 0.01, 0, 1)
    A -= cone(y0 - AX + 0.001, 0.35, -1); A -= cone(y1 + AX - 0.001, 0.35, 1)
A, B = one(A, "leafA"), one(B, "leafB")
both = Compound(children=[A, B]); save("hinged_sd_case", both)
def turn(deg): return Pos(0, 0, H) * Rot(0, -deg, 0) * Pos(0, 0, -H) * B
sweep = {d: round(clash(A, turn(d)), 4) for d in range(0, 181, 15)}
report["hinge_checks"] = dict(printed_min_gap_mm=round(A.distance_to(B), 3), overlap_mm3_by_angle=sweep)
save("pose_case_left", A, True); save("pose_case_right_open", turn(70), True)
# captive test: sliding the right leaf along the hinge or lifting it must collide
report["hinge_checks"]["captive_overlap_mm3"] = {n: round(clash(A, Pos(*v) * B), 2) for n, v in
    dict(slide_y=(0, 1.5, 0), lift_z=(0, 0, 1.5), pull_x=(1.5, 0, 0)).items()}
(OUT / "report.json").write_text(json.dumps(report, indent=1)); print(json.dumps(report, indent=1))
