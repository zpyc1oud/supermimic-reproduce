# SuperMimic on LAFAN1

[**Reproduction report (PDF)**](report/supermimic-reproduction.pdf) · [LaTeX source and build instructions](report/)

An independent training and evaluation study of SuperMimic for the Unitree G1. The experiment uses all 40 LAFAN1 training motions (441,140 frames at 50 Hz) and follows the SuperMimic arm of Figure 4(a). [Paper](https://arxiv.org/abs/2610.28480) · [Upstream implementation](https://github.com/HybridRobotics/supermimic)

| Training checkpoint | Mean normalized return ↑ | Early terminations ↓ |
| --- | ---: | ---: |
| Paper reference at 1.2 h | 0.82 | — |
| This run at 1.2 h (38,061 iterations) | **0.8494** | **0 / 40** |
| Final checkpoint at 3 h (100,564 iterations) | **0.8757** | **0 / 40** |

Across all 28 evaluated checkpoints, the first observed score at or above 0.82 was 0.8210 at 0.793 h, with 2 early terminations. The first checkpoint with zero early terminations scored 0.8394 at iteration 28,000. The 1.2 h comparison is descriptive because the run uses a later source snapshot and a single training seed.

[Checkpoint table](results/lafan1/checkpoint_summary.csv) · [Final per-motion scores](results/lafan1/000100564.csv) · [Overlay video](results/lafan1/tracking_overlay.mp4) · [Side-by-side video](results/lafan1/tracking_comparison.mp4) · [Chinese summary](results/lafan1/report.md)

The overlay shows the ground-truth reference in solid gold and the policy's actual MuJoCo motion in translucent blue. Both poses share the same camera, coordinates, and playback time.

[![Overlay preview for run1_subject5](results/lafan1/tracking_overlay_preview.png)](results/lafan1/tracking_overlay.mp4)

![Learning curve across verified LAFAN1 checkpoints](results/lafan1/learning_curve.png)

Training completed on one H100 with 4,096 parallel environments, up to checkpoint 100,564 (3 h). The local training entry point runs upstream model and policy updates with Adam, a cosine learning-rate schedule, and ten frames of proprioception. Evaluation rolls out from each reference clip's first frame with fixed friction, deterministic actions, and no observation noise. Returns are divided by the maximum possible return over the full clip and averaged across clips. This measures coverage of training motions.

## Does the gradient direction matter?

**The exact BPTT direction improved the learned-model objective in all three paired seeds. The improvement did not transfer to an advantage over the norm-matched control in MuJoCo.**

| Outcome (mean over three paired seeds) | No update | Scrambled signs | BPTT | BPTT − scrambled |
| --- | ---: | ---: | ---: | ---: |
| Held-out imagined objective | 6.63113 | 6.63215 | **6.69283** | +0.06068 |
| Full-clip MuJoCo normalized return | 0.51368 | **0.56131** | 0.53114 | −0.03017 |

![Paired gradient intervention results](results/gradient/gradient_ablation.png)

[Per-seed analysis and interpretation](results/gradient/gradient_analysis.md)

The paired intervention starts all arms from the same checkpoint and freezes the world model and critic. For each of three paired seeds, the two update arms receive the same replay starts and rollout randomness over 24 updates at horizon 32. Both apply globally normalized parameter steps of length 0.02. The BPTT arm uses the computed gradient. The control randomizes its coordinate signs while preserving magnitudes. A third arm makes no updates. Outcomes are measured on separately sampled replay batches and on the full 40-clip MuJoCo benchmark. The analysis reports paired contrasts by seed. This local intervention tests the usefulness of gradient direction at one checkpoint, while a full learning-speed comparison against PPO would require a separate equal-budget training study.

## Reproducibility

- Upstream `HybridRobotics/supermimic` snapshot `abc124c1bd5976341034668af3d12c087f2f1f55` with the companion `mjlab_research` source. Runtime: Python 3.13, PyTorch 2.10 + CUDA 12.8, MuJoCo 3.16, MuJoCo Warp 3.16, Warp 1.19 CUDA 12.
- [`protocol/`](protocol) contains the training, evaluation, plotting, and playback entry points. The shell launchers target the original shared-server layout. The Python entry points accept local paths or upstream CLI flags.
- [`gradient_ablation.py`](gradient_ablation.py) implements the intervention. [`analyze_gradient.py`](analyze_gradient.py) produces paired tables and plots from its simulator evaluations.
