"""Blender Cycles Hero Studio Still & Animated Simulation Video Renderer for Marble Race Tower.

Usage:
  Still: blender -b -P render_tower.py -- still <rev_dir> <color_hex> [out_png]
  Video: blender -b -P render_tower.py -- video <rev_dir> <color_hex> [out_mp4]
"""
import json
import math
import sys
from pathlib import Path
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
mode = argv[0]
rev_dir = Path(argv[1]).resolve()
hex_col = argv[2].lstrip("#")
out_path = Path(argv[3]).resolve() if len(argv) > 3 else None

tower_rgb = tuple(int(hex_col[i:i+2], 16) / 255.0 for i in (0, 2, 4)) + (1.0,)
out_dir = rev_dir / "out"
stl_path = sorted(out_dir.glob("tower_*.stl"))[0]

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene

# Import tower
bpy.ops.wm.stl_import(filepath=str(stl_path))
tower = bpy.context.object
tower.name = "MarbleTower"
tm = bpy.data.materials.new("TowerMat")
tm.use_nodes = True
bsdf = tm.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = tower_rgb
bsdf.inputs["Roughness"].default_value = 0.34
bsdf.inputs["Coat Weight"].default_value = 0.15
tower.data.materials.append(tm)

# Bounding box
pts = [tower.matrix_world @ v.co for v in tower.data.vertices]
lo = Vector([min(p[i] for p in pts) for i in range(3)])
hi = Vector([max(p[i] for p in pts) for i in range(3)])
c = (lo + hi) / 2
size = (hi - lo).length

# Studio backdrop floor
bpy.ops.mesh.primitive_plane_add(size=8000, location=(0, 0, lo.z - 0.05))
fl = bpy.context.object
fm = bpy.data.materials.new("Floor")
fm.use_nodes = True
fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.86, 0.87, 0.89, 1)
fm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.82
fl.data.materials.append(fm)

# World
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.93, 0.95, 0.99, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.55

# 3-point studio lighting
for d, e, s, col in (
    ((-1.0, -0.7, 1.3), 1.15, 0.9, (1.0, 0.98, 0.95)),
    ((1.3, -0.3, 0.8), 0.45, 1.3, (0.92, 0.96, 1.0)),
    ((0.2, 1.4, 1.1), 0.55, 1.0, (1.0, 1.0, 1.0)),
):
    l = bpy.data.lights.new("area", "AREA")
    l.size = size * s
    l.energy = e * size * size * 20
    l.color = col
    o = bpy.data.objects.new("area", l)
    sc.collection.objects.link(o)
    o.location = c + Vector(d) * size * 1.35
    o.rotation_euler = (c - o.location).to_track_quat("-Z", "Y").to_euler()

# Camera
cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 62
cam_data.clip_end = 10000
cam = bpy.data.objects.new("cam", cam_data)
sc.collection.objects.link(cam)
sc.camera = cam

# GPU Cycles setup
sc.render.engine = "CYCLES"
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

MARBLE_COLS = [
    (0.92, 0.12, 0.10, 1),  # glossy crimson
    (0.96, 0.72, 0.05, 1),  # gold
    (0.08, 0.80, 0.42, 1),  # emerald
    (0.85, 0.88, 0.92, 1),  # chrome steel
    (0.95, 0.25, 0.65, 1),  # magenta
    (0.10, 0.75, 0.95, 1),  # cyan
]

if mode == "still":
    cam_dir = Vector((-0.55, -1.0, 0.35)).normalized()
    cam.location = c + cam_dir * size * 1.85
    cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()

    # Optional: place marbles at spawn or mid-race if trajectories exist
    traj_file = out_dir / "sim_trajectories.json"
    if traj_file.exists():
        traj = json.loads(traj_file.read_text())
        R = traj["marble_radius_mm"]
        mid_f = traj["frames"][min(len(traj["frames"]) // 3, len(traj["frames"]) - 1)]
        for i, p in enumerate(mid_f["pos"]):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=R, segments=24, ring_count=16, location=tuple(p))
            sp = bpy.context.object
            mm = bpy.data.materials.new(f"M{i}")
            mm.use_nodes = True
            mb = mm.node_tree.nodes["Principled BSDF"]
            mb.inputs["Base Color"].default_value = MARBLE_COLS[i % len(MARBLE_COLS)]
            mb.inputs["Metallic"].default_value = 0.75
            mb.inputs["Roughness"].default_value = 0.12
            sp.data.materials.append(mm)

    sc.cycles.samples = 32
    sc.render.resolution_x, sc.render.resolution_y = 1200, 1500
    dst = out_path or (rev_dir.parent / "renders" / f"{rev_dir.name}_hero.png")
    dst.parent.mkdir(exist_ok=True)
    sc.render.filepath = str(dst)
    bpy.ops.render.render(write_still=True)
    print("RENDERED STILL:", dst)

elif mode == "video":
    traj = json.loads((out_dir / "sim_trajectories.json").read_text())
    R = traj["marble_radius_mm"]
    frames = traj["frames"]
    n_marbles = len(frames[0]["pos"])

    # Create animated marble spheres
    spheres = []
    for i in range(n_marbles):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=R, segments=20, ring_count=14, location=tuple(frames[0]["pos"][i]))
        sp = bpy.context.object
        mm = bpy.data.materials.new(f"M{i}")
        mm.use_nodes = True
        mb = mm.node_tree.nodes["Principled BSDF"]
        mb.inputs["Base Color"].default_value = MARBLE_COLS[i % len(MARBLE_COLS)]
        mb.inputs["Metallic"].default_value = 0.78
        mb.inputs["Roughness"].default_value = 0.12
        sp.data.materials.append(mm)
        spheres.append(sp)

    # Use EEVEE Next GPU rasterizer for fast, smooth 180-frame 3D animation (~20-30s total)
    sc.render.engine = "BLENDER_EEVEE_NEXT"
    sc.eevee.taa_render_samples = 16
    sc.render.resolution_x, sc.render.resolution_y = 720, 900
    tmp_dir = rev_dir / "out" / "vid_frames"
    if tmp_dir.exists():
        for old in tmp_dir.glob("f_*.png"):
            old.unlink()
    tmp_dir.mkdir(exist_ok=True)

    # 135-180 frames at 20 fps (~7-9s real-time marble race)
    step = max(1, round(len(frames) / 160))
    sel_frames = frames[::step]
    img_paths = []

    for fi, fdata in enumerate(sel_frames):
        # Gentle slow turntable orbit so the viewer sees the full 3D tower!
        ang = -0.55 + (fi / max(1, len(sel_frames) - 1)) * (math.pi * 0.85)
        cam_dir = Vector((math.sin(ang), -math.cos(ang), 0.34)).normalized()
        cam.location = c + cam_dir * size * 1.9
        cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()

        for i, p in enumerate(fdata["pos"]):
            spheres[i].location = tuple(p)

        fp = tmp_dir / f"f_{fi:04d}.png"
        sc.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        img_paths.append(fp)

    print("FRAMES_DIR:", tmp_dir, "COUNT:", len(img_paths))
