# Kinetic Marble Race Tower

[Final run](marble-race-tower/renders/rev3_sim.mp4) · [CAD exports](marble-race-tower/rev3/out) · [Fusion guide](marble-race-tower/rev3/fusion-guide.md)

![Three design revisions](marble-race-tower/renders/telemetry_elevation.png)

The brief was a dual-lane race within a 200 mm diameter and 400 mm height. The AI-assisted CAD study deliberately introduced three failure modes. In the baseline simulation, marbles escaped a bend or stalled. Banking the bend, raising the guardrail and steepening the transfer brought three of six home. Enlarging the funnel throat from 11.4 to 18 mm brought all six home in the final run. Physical printing and fit remain untested.

## Run the viewer

From the repository root run

    python -m http.server 8765 --bind 127.0.0.1 --directory marble-race-tower

Open http://127.0.0.1:8765/webapp/ with internet access for the browser libraries. Switch revisions with the arrows and press Space to add a marble. The viewer replays recorded trajectories. To recalculate a run with the Python simulation dependencies installed, run `python marble-race-tower/sim.py marble-race-tower/rev3`.

## Archive

Each revision includes its generator, geometry, reports and trajectories. Blender scripts and finished videos are included. Earlier CAD exercises and renders live in cad/ and renders/.
