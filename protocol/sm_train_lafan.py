import json
import inspect
import math
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from textwrap import dedent

import torch
from mujoco_warp import OverflowType
from mjlab.sim.sim import SimulationCfg
from mjlab.utils import torch as mjlab_torch


def configure_torch_backends():
    # Torch 2.10's Inductor still queries the legacy TF32 flags for GEMM padding.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


mjlab_torch.configure_torch_backends = configure_torch_backends

apply_warp_options = SimulationCfg.apply_wp_opt


def configure_warp_options(config, options):
    apply_warp_options(config, options)
    # Preserve contact/constraint capacity warnings. Suppress only solver cap
    # printouts, which otherwise serialize thousands of GPU threads on stdout.
    options.warn_overflow &= ~(OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS)


SimulationCfg.apply_wp_opt = configure_warp_options

from supermimic.learners import policy_learner, wm_learner
from supermimic.runners import supermimic_runner as runner_module
from supermimic.scripts.train import main


def paper_adam(modules, lr, betas=(0.9, 0.999), device='cpu'):
    parameters = [param for module in modules for param in module.parameters()]
    return [torch.optim.Adam(parameters, lr=torch.tensor(lr, device=device),
                             betas=betas, fused=True, capturable=True)]


policy_learner.build_optimizers = paper_adam
wm_learner.build_optimizers = paper_adam

root = Path.cwd() / 'checkpoints'
root.mkdir(exist_ok=True)
budget = float(os.environ.get('SM_TRAIN_SECONDS', 'inf'))


class LocalRunner(runner_module.SuperMimicRunner):
    def run(self):
        self.started = time.monotonic()
        self.iteration = -1
        self.final_step = False
        self.regular_interval = self.cfg.save_interval
        self.reference_checkpoint = False
        self.initial_lrs = [(group['lr'], group['lr'].item()) for opt in (
            self.world_model_learner.optimizers + self.policy_learner.actor_optimizers +
            self.policy_learner.critic_optimizers) for group in opt.param_groups]
        config = {'runner_cfg': asdict(self.cfg), 'optimizer': 'Adam',
                  'lr_decay_iterations': 250_000, 'minimum_lr_scale': 0.03,
                  'train_time_limit_seconds': budget if math.isfinite(budget) else None}
        (root / 'runner.json').write_text(json.dumps(config, indent=2))
        run_with_snapshots(self)

    def step(self):
        self.iteration += 1
        progress = min(1.0, self.iteration / 250_000)
        scale = 0.03 + 0.97 * (1 + math.cos(math.pi * progress)) / 2
        for lr, initial in self.initial_lrs:
            lr.fill_(initial * scale)
        count = super().step()
        elapsed = time.monotonic() - self.started
        compare_now = elapsed >= 4320 and not self.reference_checkpoint
        self.reference_checkpoint |= compare_now
        self.final_step = (elapsed >= budget or
                           self.iteration + 1 >= self.cfg.max_iterations)
        self.cfg.save_interval = 1 if self.final_step or compare_now else self.regular_interval
        return count

    def iterations(self):
        for index in range(self.cfg.max_iterations):
            yield index
            if self.final_step:
                break


def save_snapshot(files, iteration, seconds):
    staging = root / f'.{iteration:09d}'
    staging.mkdir(exist_ok=True)
    for name in files:
        shutil.copy2(name, staging / Path(name).name)
    (staging / 'metadata.json').write_text(json.dumps({'iteration': iteration, 'train_seconds': seconds}))
    staging.rename(root / f'{iteration:09d}')


import supermimic.scripts.train as entry

# Reuse upstream's loop and replace only the iteration budget and sink for checkpoints.
source = dedent(inspect.getsource(runner_module.SuperMimicRunner.run))
changes = {
    'range(self.cfg.max_iterations)': 'self.iterations()',
    'uploader.submit(log_model_artifact, checkpoint_files)':
        'uploader.submit(save_snapshot, checkpoint_files, self.iteration, time.monotonic() - self.started)',
    'uploader.shutdown()': 'uploader.shutdown()\n  if upload is not None:\n    upload.result()',
}
for original, replacement in changes.items():
    if source.count(original) != 1:
        raise RuntimeError(f'Upstream training loop changed: {original}')
    source = source.replace(original, replacement)
namespace = dict(vars(runner_module), save_snapshot=save_snapshot)
exec(compile(source, inspect.getfile(runner_module) + ':local-run', 'exec'), namespace)
run_with_snapshots = namespace['run']
entry.SuperMimicRunner = LocalRunner
if __name__ == '__main__':
    main()
