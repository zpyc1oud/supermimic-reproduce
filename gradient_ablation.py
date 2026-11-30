"""Paired gradient-direction intervention with a frozen learned model."""
import copy
import json
import os
from pathlib import Path

import torch

import sm_train_lafan as launcher
from supermimic.scripts import train as entry


class GradientStudy(launcher.LocalRunner):
    def run(self):
        source = Path(os.environ['SM_STUDY_CHECKPOINT'])
        self._wm.load_bundle(torch.load(source / 'world_model.pt', map_location=self.device))
        learner = self.policy_learner
        actor, critic = learner.actor, learner.critic
        for model, filename in ((actor, 'actor.pt'), (critic, 'critic.pt')):
            model.load_state_dict(torch.load(source / filename, map_location=self.device))
        for model in (self._dynamics, self._representation, critic):
            model.eval().requires_grad_(False)
        actor.eval()
        self.env.reset()
        self._seed_sim_history()
        # Keep checkpoint normalization fixed while building the common replay buffer.
        self._flush_normalization = self._pending_norm_updates.clear
        for _ in range(96):
            self.step_collect()
        initial = copy.deepcopy(actor.state_dict())
        params = [p for p in actor.parameters() if p.requires_grad]
        original_cfg = json.loads((source.parent / 'runner.json').read_text())
        (launcher.root / 'runner.json').write_text(json.dumps(original_cfg))
        results = []

        def objective(start):
            obs = self.wm_env.reset(start.clone())
            survival, total = 1.0, 0.0
            for t in range(learner.cfg.horizon):
                obs, reward, done, _ = self.wm_env.step(actor(obs))
                total = total + learner.cfg.gamma**t * survival * reward
                survival = survival * (1 - done)
            return (total + learner._bootstrap(obs, survival, done)).mean()

        for seed in (123, 456, 789):
            torch.manual_seed(seed)
            batches = [self.wm_env.sample_initial_states().clone() for _ in range(24)]
            heldout = [self.wm_env.sample_initial_states().clone() for _ in range(4)]
            for arm, label in enumerate(('no_update', 'bptt', 'scrambled')):
                actor.load_state_dict(initial)
                signs = torch.Generator(device=self.device).manual_seed(seed)
                for i, start in enumerate(batches):
                    if arm == 0:
                        break
                    torch.manual_seed(seed * 1000 + i)
                    score = objective(start)
                    grads = torch.autograd.grad(score, params, allow_unused=True)
                    norm = torch.stack([g.norm() for g in grads if g is not None]).norm().clamp_min(1e-8)
                    with torch.no_grad():
                        for param, grad in zip(params, grads, strict=True):
                            if grad is not None:
                                if arm == 2:
                                    # Sign randomization preserves every gradient magnitude.
                                    mask = torch.randint(0, 2, grad.shape, device=grad.device, generator=signs)
                                    grad = grad.abs() * (2 * mask - 1)
                                param.add_(0.02 * grad / norm)
                with torch.no_grad():
                    values = []
                    for i, start in enumerate(heldout):
                        torch.manual_seed(seed * 1000 + 100 + i)
                        values.append(objective(start).item())
                key = seed * 10 + arm
                dst = launcher.root / f'{key:09d}'
                dst.mkdir(exist_ok=True)
                torch.save(actor.state_dict(), dst / 'actor.pt')
                if not (dst / 'world_model.pt').exists():
                    os.link(source / 'world_model.pt', dst / 'world_model.pt')
                row = dict(iteration=key, train_seconds=0, seed=seed, arm=label,
                           imagined_objective=sum(values)/len(values))
                (dst / 'metadata.json').write_text(json.dumps(row))
                results.append(row)
                print(row, flush=True)
                Path('imagined_results.json').write_text(json.dumps(results, indent=2))

    def step_collect(self):
        return launcher.runner_module.SuperMimicRunner.step(self)


if __name__ == '__main__':
    entry.SuperMimicRunner = GradientStudy
    entry.main()
