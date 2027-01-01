"""Exact 3D Rigid-Body Sphere-vs-Triangle-Mesh Marble Race Physics Simulator.

Uses trimesh + rtree AABB broadphase + exact point-to-triangle closest-point
contact resolution with full 3D linear & angular dynamics (solid sphere I = 2/5 m r^2),
Coulomb sliding/rolling friction, normal restitution, and marble-to-marble collisions.

Usage:
    python sim.py <rev_dir> [--duration 14.0] [--dt 0.001] [--fps 30]
"""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import trimesh


def closest_points_on_triangles(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Vectorized exact closest point on each triangle in `tri` (N, 3, 3) to point `p` (3,)."""
    a = tri[:, 0, :]
    b = tri[:, 1, :]
    c = tri[:, 2, :]
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    out = np.empty_like(a)

    # Region 1: vertex A
    m1 = (d1 <= 0.0) & (d2 <= 0.0)
    out[m1] = a[m1]

    # Region 2: vertex B
    m2 = (~m1) & (d3 >= 0.0) & (d4 <= d3)
    out[m2] = b[m2]

    # Region 3: edge AB
    m3 = (~m1) & (~m2) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m3):
        v = d1[m3] / (d1[m3] - d3[m3] + 1e-18)
        out[m3] = a[m3] + v[:, None] * ab[m3]

    # Region 4: vertex C
    m4 = (~m1) & (~m2) & (~m3) & (d6 >= 0.0) & (d5 <= d6)
    out[m4] = c[m4]

    # Region 5: edge AC
    m5 = (~m1) & (~m2) & (~m3) & (~m4) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m5):
        w = d2[m5] / (d2[m5] - d6[m5] + 1e-18)
        out[m5] = a[m5] + w[:, None] * ac[m5]

    # Region 6: edge BC
    m6 = (~m1) & (~m2) & (~m3) & (~m4) & (~m5) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m6):
        w = (d4[m6] - d3[m6]) / ((d4[m6] - d3[m6]) + (d5[m6] - d6[m6]) + 1e-18)
        out[m6] = b[m6] + w[:, None] * (c[m6] - b[m6])

    # Region 7: inside face
    m7 = ~(m1 | m2 | m3 | m4 | m5 | m6)
    if np.any(m7):
        denom = 1.0 / (va[m7] + vb[m7] + vc[m7] + 1e-18)
        v = vb[m7] * denom
        w = vc[m7] * denom
        out[m7] = a[m7] + v[:, None] * ab[m7] + w[:, None] * ac[m7]

    return out


def run_sim(rev_dir: Path, duration: float = 14.0, dt: float = 0.001, fps: int = 30):
    t0 = time.time()
    out_dir = rev_dir / "out"
    meta = json.loads((out_dir / "meta.json").read_text())
    stl_candidates = sorted(out_dir.glob("tower_*.stl"))
    if not stl_candidates:
        raise FileNotFoundError(f"No tower_*.stl in {out_dir}")
    stl_path = stl_candidates[0]
    mesh = trimesh.load(stl_path, force="mesh")
    tris = np.asarray(mesh.triangles, dtype=np.float64)
    rtree_idx = mesh.triangles_tree

    R = float(meta.get("marble_radius_mm", 6.0))
    spawns = meta["spawns"]
    n_marbles = len(spawns)
    fz = meta["finish_zone"]

    # Physics parameters (mm, s)
    g = np.array([0.0, 0.0, -9810.0])  # mm/s^2
    restitution = 0.30
    mu_slide = 0.22
    c_rr = 0.024  # constant Coulomb rolling resistance on 0.2mm FDM layer ridges
    roll_damp = 0.08
    marble_restitution = 0.65

    # Staggered release times so marbles race cleanly without overlapping at t=0
    release_times = [0.05 + (i // 2) * 0.55 + (i % 2) * 0.02 for i in range(n_marbles)]

    pos = np.array([s[:3] for s in spawns], dtype=np.float64)
    vel = np.zeros((n_marbles, 3), dtype=np.float64)
    omega = np.zeros((n_marbles, 3), dtype=np.float64)
    active = np.zeros(n_marbles, dtype=bool)
    finished_time = [None] * n_marbles
    derailed_time = [None] * n_marbles
    derailed_pos = [None] * n_marbles
    stall_timer = np.zeros(n_marbles, dtype=np.float64)
    stall_anchor = pos.copy()
    stalled_time = [None] * n_marbles
    stalled_pos = [None] * n_marbles
    max_speed = np.zeros(n_marbles, dtype=np.float64)

    n_steps = int(round(duration / dt))
    frame_stride = max(1, int(round((1.0 / fps) / dt)))
    frames = []

    search_pad = R + 1.5

    for step in range(n_steps + 1):
        t = step * dt

        # Release marbles on schedule
        for i in range(n_marbles):
            if not active[i] and t >= release_times[i]:
                active[i] = True

        # Record frame
        if step % frame_stride == 0:
            frames.append({
                "t": round(t, 4),
                "pos": [[round(float(x), 2) for x in pos[i]] for i in range(n_marbles)],
                "speed": [round(float(np.linalg.norm(vel[i])), 1) for i in range(n_marbles)],
            })

        if step == n_steps:
            break

        # Integrate active marbles
        for i in range(n_marbles):
            if not active[i] or derailed_time[i] is not None:
                continue

            vel[i] += g * dt
            pos[i] += vel[i] * dt

            # Broadphase query against tower triangles
            p = pos[i]
            bbox = (
                p[0] - search_pad, p[1] - search_pad, p[2] - search_pad,
                p[0] + search_pad, p[1] + search_pad, p[2] + search_pad,
            )
            cand = list(rtree_idx.intersection(bbox))
            if cand:
                c_tris = tris[cand]
                cp = closest_points_on_triangles(p, c_tris)
                diff = p - cp
                dist2 = np.einsum("ij,ij->i", diff, diff)
                hit_mask = dist2 < (R * R)
                if np.any(hit_mask):
                    h_tris = c_tris[hit_mask]
                    h_dist0 = np.sqrt(np.maximum(dist2[hit_mask], 1e-18))
                    order = np.argsort(h_dist0)
                    had_contact = False
                    for idx in order[:6]:
                        # Recalculate exact closest point after prior positional projection
                        tri_one = h_tris[idx:idx+1]
                        cp_one = closest_points_on_triangles(pos[i], tri_one)[0]
                        dv = pos[i] - cp_one
                        d = float(np.linalg.norm(dv))
                        if d >= R or d < 1e-12:
                            continue
                        had_contact = True
                        n = dv / d
                        pen = R - d
                        pos[i] += n * pen

                        # Contact point velocity v_c = v + omega x (-R n)
                        r_vec = -R * n
                        v_c = vel[i] + np.cross(omega[i], r_vec)
                        vn = float(np.dot(v_c, n))
                        if vn < 0.0:
                            e = restitution if (-vn) > 120.0 else 0.0
                            jn = -(1.0 + e) * vn
                            vel[i] += jn * n

                            # Tangential impulse (solid sphere: 1/m + r^2/I = 1 + 2.5 = 3.5)
                            vt_vec = v_c - vn * n
                            vt_mag = float(np.linalg.norm(vt_vec))
                            if vt_mag > 1e-6:
                                t_hat = vt_vec / vt_mag
                                jt_max = mu_slide * jn
                                jt = min(vt_mag / 3.5, jt_max)
                                vel[i] -= jt * t_hat
                                omega[i] += (2.5 / R) * np.cross(n, jt * t_hat)

                    # Constant rolling resistance opposing tangential motion when in contact
                    if had_contact:
                        v_mag = float(np.linalg.norm(vel[i]))
                        if v_mag > 1e-6:
                            dv_rr = min(v_mag, c_rr * 9810.0 * dt)
                            vel[i] *= (v_mag - dv_rr) / v_mag
                        vel[i] *= math.exp(-roll_damp * dt)
                        omega[i] *= math.exp(-roll_damp * dt)

            # Floor plane at z = R (desk outside tower)
            if pos[i, 2] < R and math.hypot(pos[i, 0], pos[i, 1]) > 105.0:
                pos[i, 2] = R
                if vel[i, 2] < 0:
                    vel[i, 2] = -0.2 * vel[i, 2]
                vel[i, :2] *= 0.95

            spd = float(np.linalg.norm(vel[i]))
            if spd > max_speed[i]:
                max_speed[i] = spd

            # Check finish zone
            in_finish = (
                fz["x_min"] <= pos[i, 0] <= fz["x_max"]
                and fz["y_min"] <= pos[i, 1] <= fz["y_max"]
                and fz["z_min"] <= pos[i, 2] <= fz["z_max"]
            )
            if in_finish and finished_time[i] is None:
                finished_time[i] = round(t - release_times[i], 3)

            # Check derailment (left the 106 mm tower cylinder while still elevated, or fell to desk outside base)
            rad = math.hypot(pos[i, 0], pos[i, 1])
            if finished_time[i] is None and (rad > 108.0 or pos[i, 2] < -5.0):
                derailed_time[i] = round(t - release_times[i], 3)
                derailed_pos[i] = [round(float(x), 2) for x in pos[i]]

            # Check stall / jam via net displacement (< 16 mm over 1.8 s while above finish zone)
            if finished_time[i] is None and derailed_time[i] is None and pos[i, 2] > fz["z_max"] + 10.0:
                if float(np.linalg.norm(pos[i] - stall_anchor[i])) < 16.0:
                    stall_timer[i] += dt
                    if stall_timer[i] >= 1.8 and stalled_time[i] is None:
                        stalled_time[i] = round(t - release_times[i], 3)
                        stalled_pos[i] = [round(float(x), 2) for x in pos[i]]
                else:
                    stall_anchor[i] = pos[i].copy()
                    stall_timer[i] = 0.0

        # Marble-to-marble collisions
        for i in range(n_marbles):
            if not active[i] or derailed_time[i] is not None:
                continue
            for j in range(i + 1, n_marbles):
                if not active[j] or derailed_time[j] is not None:
                    continue
                d_vec = pos[j] - pos[i]
                dist2 = float(np.dot(d_vec, d_vec))
                min_d = 2.0 * R
                if dist2 < min_d * min_d and dist2 > 1e-12:
                    dist = math.sqrt(dist2)
                    n = d_vec / dist
                    pen = 0.5 * (min_d - dist)
                    pos[i] -= n * pen
                    pos[j] += n * pen
                    rv = vel[j] - vel[i]
                    vn = float(np.dot(rv, n))
                    if vn < 0.0:
                        imp = -0.5 * (1.0 + marble_restitution) * vn
                        vel[i] -= imp * n
                        vel[j] += imp * n

    # Summarize per-marble outcomes
    marbles_summary = []
    n_finished = 0
    n_derailed = 0
    n_stalled = 0
    for i in range(n_marbles):
        if finished_time[i] is not None:
            status = "finished"
            n_finished += 1
        elif derailed_time[i] is not None:
            status = "derailed"
            n_derailed += 1
        elif stalled_time[i] is not None:
            status = "stalled_or_jammed"
            n_stalled += 1
        else:
            status = "in_progress_timeout"
        marbles_summary.append({
            "id": i,
            "lane": "A" if i % 2 == 0 else "B",
            "release_s": round(release_times[i], 3),
            "status": status,
            "finish_time_s": finished_time[i],
            "derailed_time_s": derailed_time[i],
            "derailed_pos_mm": derailed_pos[i],
            "stalled_time_s": stalled_time[i],
            "stalled_pos_mm": stalled_pos[i],
            "final_pos_mm": [round(float(x), 2) for x in pos[i]],
            "max_speed_mm_s": round(float(max_speed[i]), 1),
        })

    result = {
        "rev": rev_dir.name,
        "stl": stl_path.name,
        "duration_s": duration,
        "dt_s": dt,
        "fps": fps,
        "sim_wall_s": round(time.time() - t0, 2),
        "n_marbles": n_marbles,
        "n_finished": n_finished,
        "n_derailed": n_derailed,
        "n_stalled_or_jammed": n_stalled,
        "completion_rate_pct": round(100.0 * n_finished / n_marbles, 1),
        "marbles": marbles_summary,
    }

    (out_dir / "sim_report.json").write_text(json.dumps(result, indent=2))
    (out_dir / "sim_trajectories.json").write_text(json.dumps({
        "rev": rev_dir.name,
        "marble_radius_mm": R,
        "fps": fps,
        "frames": frames,
    }))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rev_dir", type=Path)
    ap.add_argument("--duration", type=float, default=14.0)
    ap.add_argument("--dt", type=float, default=0.001)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()
    run_sim(args.rev_dir, args.duration, args.dt, args.fps)
