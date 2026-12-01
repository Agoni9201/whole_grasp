# Recorded active-observation noise regression data

`active_noise_20261117.json` contains the original float32 5 mm scene representatives
for three disconnected islands from local 17 November 2026 grasp logs:

- `center_stop_points`: 35 points from run `13-38-49_312969_p25113`, the component
  containing the saved runtime nearest point at base Z=0.266853 m.
- `side2_stop_points`: 8 points from run `14-06-37_526214_p34581`, containing the
  saved runtime nearest point at base Z=0.218082 m.
- `side2_rejected_points`: 35 points from run `14-14-36_499160_p39518`, the compact
  0.240–0.267 m island implicated by the offline rejected-route reconstruction.

The first two records include the exact saved finger capsule endpoints. `target`
and the test-generated table are synthetic geometric support; no images, models,
drivers, or live hardware are needed. Tests check removal through the production
active-route choke point and crossing the original capsule-clearance thresholds.
