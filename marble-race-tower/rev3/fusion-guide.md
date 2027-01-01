# Marble race tower, Rev 3: Fusion and printing guide

All dimensions are in mm. Z is up, the front is -Y, and z = 0 is the bottom of the base. `build_rev3.py` is the source of truth. The STEP files have no sketches or timeline, so use them to check a rebuild, not to replace one.

## Files

| File in `out/` | Use | Size | Volume |
|---|---|---|---|
| `tower_rev3` `.stl` `.step` | Simulation and renders. Too tall to print in one piece. | 199.6 x 199.0 x 400.0 | 773.3 cm³ |
| `tower_rev3_stage1_lower` `.stl` `.step` | Print part, bottom half with pins | 199.6 x 198.4 x 214.8 | 548.7 cm³ |
| `tower_rev3_stage2_upper` `.stl` `.step` | Print part, top half with sockets | 199.6 x 199.0 x 190.0 | 224.2 cm³ |

## What changed between revisions

| Parameter | Rev 1 | Rev 2 | Rev 3 | Why |
|---|---|---|---|---|
| `BANK_ANGLE_DEG` | 0 | 25 | 25 | Lane A left the flat sweep at about 1.06 m/s |
| `OUTER_WALL_H` | 3.2 | 14 | 14 | The outer wall was below the marble's centre |
| `TRANSFER_SLOPE_DEG` | 0.8 | 5 | 5 | Rolling resistance needs about 1.4° |
| `LOWER_FUNNEL_THROAT_DIA` | 11.4 | 11.4 | **18** | A 12 mm marble can't pass an 11.4 mm bore |
| Print split | none | none | **Z = 210** | 400 mm is taller than a 256 mm printer |
| Marbles finished | 0 of 6 | 3 of 6 | 6 of 6 (9 s pre-check) | Simulated with `sim.py` |

## How the model is built

Enter these in **Modify > Change Parameters** first, then build in this order.

| Group | Parameters |
|---|---|
| Marble and channel | `MARBLE_R 6`, `CHANNEL_W 15.5`, `WALL_T 2.4`, `WALL_H 11.5` |
| Lanes | `A_HELIX_R 83.5`, `B_HELIX_R 60`, `A_OVAL_R 50`, `TURN_R 27.5`, `SPRINT_X 10.5` |
| Funnels | `FUNNEL_OD 72`, `TUBE_OD 22.8`, both throats `18` |
| Frame | `BASE_D 198`, `COLUMN_R 97.1`, `COLUMN_D 5.4`, six columns at 60° |
| Joint | `SPLIT_Z 210`, `COLLAR_D 9.4`, `PIN_D 5`, `KEY_PIN_D 4`, `PIN_H 4.8`, `PIN_CLEARANCE 0.25` |

1. **Paths.** Draw each lane in plan from lines and arcs, then give it heights. The path is the centre of the channel's round floor, so banking the channel doesn't move the marble.
2. **Channels.** Loft the U-section along each path. Bank and wall height vary along the way; both ramp in and out over 28 mm at the fast sweep.
3. **Funnels.** Revolve the bowl, 35° cone, 4 mm rolled throat and drop tube. Cut the entry notch with the marble's corridor. The 18 mm bore leaves a 2.4 mm tube wall and 3 mm round the marble.
4. **Frame.** Add the base, tray, fin, columns, X-braces, struts and crown.
5. **Split collars.** Add a 9.4 mm knuckle to each column at Z = 210, centred on radius 94.8 and tapered both ways.
6. **Split.** Use **Split Body** at `SPLIT_Z`. Join the pins to the lower body and cut the sockets from the upper one.

**Why Z = 210:** lower planes in the 190 to 210 range slice lengthwise through lane B's transfer chute, which falls slowly from 206 to 185. At 210 the chute floor stays whole in stage 1. The cut crosses only the catch cup's side walls, lane A's steep dive and the frame.

**The joint:** the collar faces carry the load, and each socket is 0.6 mm deeper than its pin. The pin at 180° (the -X side) is 4 mm instead of 5 mm, so the stages only go together one way.

## Bambu Studio

Both stages fit the 256 x 256 x 256 mm volume of the X1C, P1S and A1. Print them on separate plates, in the orientation they're exported in.

| Setting | Value |
|---|---|
| Nozzle / layer height | 0.4 mm / 0.20 mm |
| Filament | PLA for stiffness, PETG for toughness |
| Wall loops | 3 |
| Infill | 15% gyroid |
| Supports | Tree (auto), for the undersides of tracks and funnels |
| Seam | Aligned or back, away from the channel floors |
| Brim | Stage 1: none. Stage 2: 5 mm outer brim |

- **Stage 2 needs the brim.** It stands on about 710 mm² of separate small faces: the collars, a few cut braces and the cut track walls.
- **Block supports inside the sockets and both drop tubes.** The sockets have 45° roofs and the tubes are vertical, so neither needs them.
- **Keep supports easy to remove from the channels.** Some will land on the track below. Smooth any scars on the floors, because a bump can stop a marble.
- **Test the fit first.** Print one pin and socket. If it's tight, raise `PIN_CLEARANCE` to 0.30 and rebuild.

To assemble, line up the thin pin, press the stages together and run a marble down each lane. Glue the collar faces once both lanes run clean.
