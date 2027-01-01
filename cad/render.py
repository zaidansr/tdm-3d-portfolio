import bpy, sys, math
from mathutils import Vector
from pathlib import Path
root = Path(__file__).resolve().parent.parent; name = sys.argv[sys.argv.index("--") + 1]
OR, GR, WH = (0.9, 0.22, 0.03, 1), (0.05, 0.06, 0.07, 1), (0.75, 0.75, 0.72, 1)
S = {"gauge": ([("fit_gauge_block", GR), ("pose_gauge_pin", OR)], (-.55, -1, .95)),
     "enclosure": ([("enclosure_base", GR), ("pose_enclosure_lid_lifted", OR)], (-1, -.9, .6)),
     "case": ([("pose_case_left", GR), ("pose_case_right_open", OR)], (-.75, -1, .9)),
     "hinge_section": ([("pose_case_left", GR), ("hinge_right", OR)], (.35, -1, .9))}
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
objs = []
for f, col in S[name][0]:
    src = root / "cad/out" / f"{f}.stl"
    bpy.ops.wm.stl_import(filepath=str(src)); o = bpy.context.object; objs.append(o)
    m = bpy.data.materials.new(f); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = col; b.inputs["Roughness"].default_value = .5; o.data.materials.append(m)
pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
lo = Vector([min(p[i] for p in pts) for i in range(3)]); hi = Vector([max(p[i] for p in pts) for i in range(3)])
c = (lo + hi) / 2; size = (hi - lo).length
bpy.ops.mesh.primitive_plane_add(size=4000, location=(0, 0, lo.z - .02)); fl = bpy.context.object
m = bpy.data.materials.new("floor"); m.use_nodes = True; m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = WH; fl.data.materials.append(m)
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.9, .93, 1, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .45
for d, e, s in (((-1, -.6, 1.6), 1.0, 1), ((1.3, -.2, .9), .35, 1.5)):
    l = bpy.data.lights.new("a", "AREA"); l.size = size * s; l.energy = e * size * size * 22
    o = bpy.data.objects.new("a", l); sc.collection.objects.link(o); o.location = c + Vector(d) * size * 1.3
    o.rotation_euler = (c - o.location).to_track_quat("-Z", "Y").to_euler()
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam
d = Vector(S[name][1]).normalized(); cam.data.lens = 65; cam.location = c + d * size * 2.45; cam.data.clip_end = 10000
cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
sc.render.engine = "CYCLES"; sc.cycles.samples = 24; sc.cycles.use_denoising = True
pr = bpy.context.preferences.addons["cycles"].preferences
try:
    pr.compute_device_type = "OPTIX"; pr.get_devices()
    for x in pr.devices: x.use = True
    sc.cycles.device = "GPU"
except Exception as e: print("CPU", e)
sc.view_settings.view_transform = "AgX"
sc.render.resolution_x, sc.render.resolution_y = 1500, 1000
sc.render.filepath = str(root / f"renders/{name}.png"); bpy.ops.render.render(write_still=True)
