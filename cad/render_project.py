"""Generic studio Cycles renderer for any project with render_spec.json.
Usage: blender -b -P cad/render_project.py -- <project_dir>
"""
import json
import sys
from pathlib import Path
import bpy
from mathutils import Vector

proj_dir = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
spec = json.loads((proj_dir / "render_spec.json").read_text())
out_dir = proj_dir / "out"
renders_dir = proj_dir.parent.parent / "renders"
renders_dir.mkdir(exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
objs = []

for stl_stem, col in spec["parts"]:
    src = out_dir / f"{stl_stem}.stl"
    if not src.exists():
        print(f"MISSING: {src}", file=sys.stderr)
        sys.exit(1)
    bpy.ops.wm.stl_import(filepath=str(src))
    o = bpy.context.object
    objs.append(o)
    m = bpy.data.materials.new(stl_stem)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = tuple(col)
    bsdf.inputs["Roughness"].default_value = 0.45
    o.data.materials.append(m)

pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
lo = Vector([min(p[i] for p in pts) for i in range(3)])
hi = Vector([max(p[i] for p in pts) for i in range(3)])
c = (lo + hi) / 2
size = (hi - lo).length

bpy.ops.mesh.primitive_plane_add(size=6000, location=(c.x, c.y, lo.z - 0.05))
fl = bpy.context.object
fm = bpy.data.materials.new("floor")
fm.use_nodes = True
fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.78, 0.78, 0.76, 1)
fm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85
fl.data.materials.append(fm)

w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.92, 0.94, 0.98, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.45

for d, e, s in (((-1.0, -0.6, 1.6), 1.0, 1.0), ((1.3, -0.2, 0.9), 0.35, 1.5)):
    l = bpy.data.lights.new("area", "AREA")
    l.size = size * s
    l.energy = e * size * size * 22
    o = bpy.data.objects.new("area", l)
    sc.collection.objects.link(o)
    o.location = c + Vector(d) * size * 1.35
    o.rotation_euler = (c - o.location).to_track_quat("-Z", "Y").to_euler()

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
d = Vector(spec.get("cam", [-0.8, -1.0, 0.75])).normalized()
cam.data.lens = 65
cam.location = c + d * size * 2.35
cam.data.clip_end = 10000
cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()

sc.render.engine = "CYCLES"
sc.cycles.samples = 24
sc.cycles.use_denoising = True
pr = bpy.context.preferences.addons["cycles"].preferences
try:
    pr.compute_device_type = "OPTIX"
    pr.get_devices()
    for x in pr.devices:
        x.use = True
    sc.cycles.device = "GPU"
except Exception as e:
    print("CPU fallback:", e)

sc.view_settings.view_transform = "AgX"
sc.render.resolution_x, sc.render.resolution_y = 1400, 950
out_png = renders_dir / f"{spec['name']}.png"
sc.render.filepath = str(out_png)
bpy.ops.render.render(write_still=True)
print("RENDERED:", out_png)
