# Demo rollouts

`*.gif` are deterministic-policy rollouts of trained **single-task** agents, rendered offscreen by `scripts/make_demo.py` from the checkpoints saved during the M3 calibration (`results/calibration/<task>/custom_seed*.pt`). The multi-task agents of the final runs did not keep checkpoints, so they are not shown. Each GIF shows the first successful episode of 10 evaluation episodes; the bar at the bottom marks success. Meta-World GIFs keep every 4th frame.

| task | checkpoint | success rate (10 episodes) |
|---|---|---|
| fetch_reach | seed 0 | 1.0 |
| fetch_push | seed 1 | 1.0 |
| fetch_push_wide | seed 0 | 0.6 |
| mw_drawer-close | seed 0 | 1.0 |
| mw_door-open | seed 0 | 0.9 |
| mw_reach | seed 0 | 1.0 |
| mw_button-press-topdown | seed 0 | 1.0 |

Details: `reports/demo_rollouts.csv`. Regenerate one: `PYTHONPATH=. python scripts/make_demo.py --task mw_reach --ckpt results/calibration/mw_reach/custom_seed0.pt`. A contact sheet is `reports/figures/m12_demo_contact_sheet.png`.
