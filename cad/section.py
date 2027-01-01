"""2D section through the hinge axis (x-y plane at z=10), from the exported STL."""
import trimesh, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parent.parent
m = trimesh.load(R / "cad/out/hinged_sd_case.stl")
fig, ax = plt.subplots(figsize=(9, 3.6))
for p in m.split():
    col = "#1d2023" if p.centroid[0] < 0 else "#e4572e"
    s = p.section(plane_origin=[0, 0, 9.99], plane_normal=[0, 0, 1])
    for poly in s.to_2D(to_2D=trimesh.transformations.translation_matrix([0, 0, -9.99]))[0].polygons_full:
        xs, ys = poly.exterior.xy; ax.fill(ys, xs, color=col, lw=0)
        for h in poly.interiors: hx, hy = h.xy; ax.fill(hy, hx, color="white", lw=0)
ax.set_xlim(-37, 37); ax.set_ylim(-9, 9); ax.set_aspect("equal")
ax.set_xlabel("along hinge (mm)"); ax.set_ylabel("across (mm)")
fig.tight_layout(); fig.savefig(R / "renders/hinge_section.png", dpi=170, bbox_inches="tight")
