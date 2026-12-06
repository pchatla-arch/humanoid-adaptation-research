# Actual G1 integration smoke — scenario seed 61050
Completed 30 rollouts across 15 cells, 2 paired scenarios/cell, CPU JAX. The simulator executed and the on-pod validator and analyzer reported PASS; this is a development integration diagnostic, not evidence of new DECIDE superiority. No new controller training. The four selected plots were captured from the actual analyzer outputs. All episode rows, manifest, checksums and completion/status are included. Full 15 raw NPZ traces and all 18 rendered plots are retained on persistent volume of dedicated RunPod `u6lrn7uhr1avs6`, run directory `/workspace/decide-runpod/runs/g1_smoke_20261206T071707Z_161`, with SHA256SUMS. The smoke lacks the full action grid; headroom.json is empty by design. Do not interpret two episodes as generalizable performance. The screening run and second seed are separate experiments in progress.

| Source | Path |
|---|---|
| Episode rows | [episodes.csv](run/episodes.csv) |
| Cell summary | [cells.csv](analysis/cells.csv) |
| Manifest | [manifest.json](run/manifest.json) |
| Motor fault without correction | [trace](analysis/trace_motor_055__none__d-1.png) |
| Motor fault with full correction | [trace](analysis/trace_motor_055__w100__d0.png) |
| Sensor fault without correction | [trace](analysis/trace_sensor_055__none__d-1.png) |
| Sensor fault with full correction | [trace](analysis/trace_sensor_055__w100__d0.png) |
