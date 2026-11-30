# SuperMimic on LAFAN1

An independent training and evaluation study of SuperMimic for the Unitree G1. The experiment uses all 40 LAFAN1 training motions (441,140 frames at 50 Hz) and follows the SuperMimic arm of Figure 4(a). [Paper](https://arxiv.org/abs/2610.28480) · [Upstream implementation](https://github.com/HybridRobotics/supermimic)

| Training checkpoint | Mean normalized return ↑ | Early terminations ↓ |
| --- | ---: | ---: |
| Paper reference at 1.2 h | 0.82 | — |
| This run at 1.2 h (38,061 iterations) | **0.8494** | **0 / 40** |

The [checkpoint table](results/lafan1/checkpoint_summary.csv) and [learning curve](results/lafan1/learning_curve.png) cover the 25 evaluations verified through iteration 92,000. The best score in this subset is 0.8694 with zero early terminations. The final checkpoint and gradient study are pending evaluation.

![Learning curve across verified LAFAN1 checkpoints](results/lafan1/learning_curve.png)

Training completed on one H100 with 4,096 parallel environments, up to checkpoint 100,564 (3 h). The local training entry point runs upstream model and policy updates with Adam, a cosine learning-rate schedule, and ten frames of proprioception. Evaluation rolls out from each reference clip's first frame with fixed friction, deterministic actions, and no observation noise. Returns are divided by the maximum possible return over the full clip and averaged across clips. This measures coverage of training motions.

## Does the gradient direction matter?

The paired intervention starts all arms from the same checkpoint and freezes the world model and critic. For each of three paired seeds, the two update arms receive the same replay starts and rollout randomness over 24 updates at horizon 32. Both apply globally normalized parameter steps of length 0.02. The BPTT arm uses the computed gradient. The control randomizes its coordinate signs while preserving magnitudes. A third arm makes no updates. Outcomes are measured on separately sampled replay batches and on the full 40-clip MuJoCo benchmark. The analysis reports paired contrasts by seed. This local intervention tests the usefulness of gradient direction at one checkpoint, while a full learning-speed comparison against PPO would require a separate equal-budget training study.

## Reproducibility

- Upstream `HybridRobotics/supermimic` snapshot `abc124c1bd5976341034668af3d12c087f2f1f55` with the companion `mjlab_research` source. Runtime: Python 3.13, PyTorch 2.10 + CUDA 12.8, MuJoCo 3.16, MuJoCo Warp 3.16, Warp 1.19 CUDA 12.
- [`protocol/`](protocol) contains the training, evaluation, plotting, and playback entry points. The shell launchers target the original shared-server layout. The Python entry points accept local paths or upstream CLI flags.
- [`gradient_ablation.py`](gradient_ablation.py) implements the intervention. [`analyze_gradient.py`](analyze_gradient.py) produces paired tables and plots from its simulator evaluations.
