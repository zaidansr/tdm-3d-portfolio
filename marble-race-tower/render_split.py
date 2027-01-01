"""Render exploded 2-stage Bambu Lab printable split of Rev 3."""
import sys
from pathlib import Path
import bpy
from mathutils import Vector

rev3_out = Path(__file__).resolve().parent / 'rev3/out'
s1_stl = rev3_out / "tower_rev3_stage1_lower.stl"
s2_stl = rev3_out / "tower_rev3_stage2_upper.stl"
dst = Path(__file__).resolve().parent / 'renders/rev3_split_exploded.png'

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene

objs = []
for path, col, z_off in (
    (s1_stl, (0.09, 0.11, 0.13, 1.0), 0.0),
    (s2_stl, (0.90, 0.25, 0.05, 1.0), 248.0),  # 210mm split + 38mm exploded gap
):
    bpy.ops.wm.stl_import(filepath=str(path))
    o = bpy.context.object
    o.location.z += z_off
    m = bpy.data.materials.new(path.stem)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = col
    b.inputs["Roughness"].default_value = 0.36
    b.inputs["Coat Weight"].default_value = 0.12
    o.data.materials.append(m)
    objs.append(o)

bpy.context.view_layer.update()
pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
lo = Vector([min(p[i] for p in pts) for i in range(3)])
hi = Vector([max(p[i] for p in pts) for i in range(3)])
c = (lo + hi) / 2
size = (hi - lo).length

bpy.ops.mesh.primitive_plane_add(size=8000, location=(0, 0, lo.z - 0.05))
fl = bpy.context.object
fm = bpy.data.materials.new("Floor")
fm.use_nodes = True
fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.86, 0.87, 0.89, 1)
fl.data.materials.append(fm)

w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.93, 0.95, 0.99, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.55

for d, e, s in (((-1.0, -0.7, 1.3), 1.15, 0.9), ((1.3, -0.3, 0.8), 0.45, 1.3), ((0.2, 1.4, 1.1), 0.55, 1.0)):
    l = bpy.data.lights.new("area", "AREA")
    l.size = size * s
    l.energy = e * size * size * 20
    o = bpy.data.objects.new("area", l)
    sc.collection.objects.link(o)
    o.location = c + Vector(d) * size * 1.35
    o.rotation_euler = (c - o.location).to_track_quat("-Z", "Y").to_euler()

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.lens = 62
cam.data.clip_end = 10000
cam_dir = Vector((-0.6, -1.0, 0.30)).normalized()
cam.location = c + cam_dir * size * 1.85
cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()

sc.render.engine = "CYCLES"
sc.cycles.samples = 32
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
sc.render.resolution_x, sc.render.resolution_y = 1200, 1500
sc.render.filepath = str(dst)
bpy.ops.render.render(write_still=True)
print("RENDERED SPLIT:", dst)
