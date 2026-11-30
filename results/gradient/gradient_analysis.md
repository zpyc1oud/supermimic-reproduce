# Gradient-direction ablation

| Metric | Seed | No update | Scrambled | BPTT | BPTT − scrambled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-out imagined objective | 123 | 6.56695 | 6.56821 | 6.63234 | +0.06413 |
| Held-out imagined objective | 456 | 6.67242 | 6.67274 | 6.73089 | +0.05815 |
| Held-out imagined objective | 789 | 6.65402 | 6.65549 | 6.71526 | +0.05977 |
| Held-out imagined objective | Mean | 6.63113 | 6.63215 | 6.69283 | +0.06068 |
| Full-clip simulator return | 123 | 0.51655 | 0.56371 | 0.52194 | -0.04177 |
| Full-clip simulator return | 456 | 0.52379 | 0.56324 | 0.53228 | -0.03096 |
| Full-clip simulator return | 789 | 0.50071 | 0.55698 | 0.53921 | -0.01778 |
| Full-clip simulator return | Mean | 0.51368 | 0.56131 | 0.53114 | -0.03017 |

Each line in the figure is one paired seed. The same initial actor, frozen world model and critic, replay batches, horizon, and Euclidean step size are used in both update arms. Only gradient signs differ.

This is a local intervention at one checkpoint. It tests whether the exact gradient direction helps short-horizon policy improvement under this experimental setup. It does not estimate all sources of the end-to-end speedup over PPO or test generalization to unseen motions.

## Interpretation

The exact gradient improved the held-out imagined objective relative to the norm-matched control in all three runs (paired differences +0.05815 to +0.06413). In the simulator, BPTT exceeded the no-update arm in all three runs, but the scrambled-sign control scored higher than BPTT in all three (paired differences −0.04177 to −0.01778). The results support a directional benefit for the learned objective at this checkpoint. They do not support a corresponding full-clip simulation advantage over the control.

The no-update policy used the same weights in each run, but its simulator scores ranged from 0.50071 to 0.52379. Fixed initialization, no injected noise and deterministic policy actions therefore did not guarantee identical long trajectories in this setup. Execution order was fixed and the source policy was trained only once. The three seeds vary replay starts and update randomness, so these contrasts are descriptive. The experiment does not isolate model error from horizon mismatch or simulator variability as causes of the transfer gap.

For an end-to-end test, pair multiple independently trained world models and initial actors, randomize simulator evaluation order, repeat each rollout with matched reset seeds, and compare against an equal-budget zeroth-order or PPO-WM baseline. Report simulator return separately from the imagined objective throughout training.
