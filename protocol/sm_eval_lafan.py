import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.train_utils import create_env
from supermimic.tasks.task_spec import build_actor_obs_td


@torch.inference_mode()
def evaluate(motions, checkpoints, output):
    device = 'cuda:0'
    names = json.loads((motions / 'motion_names.json').read_text())
    ends = np.load(motions / 'motion_ends.npy')
    starts = np.r_[0, ends[:-1]]
    assert len(names) == len(ends) == 40
    lengths = torch.as_tensor(ends - starts, device=device)
    config = load_runner_cfg(json.loads((checkpoints / 'runner.json').read_text()))
    env_cfg = load_env_cfg('SuperMimic-GenCoord-G1', play=True)
    env_cfg.seed = 1234
    env_cfg.events['foot_friction'].params['ranges'] = (1.0, 1.0)
    env_cfg.events['base_com'].params['ranges'] = {i: (0.0, 0.0) for i in range(3)}
    env_cfg.events['encoder_bias'].params['bias_range'] = (0.0, 0.0)
    env_cfg.commands['motion'].motion_file = str(motions)
    env_cfg.commands['motion'].joint_position_range = (0.0, 0.0)
    env = create_env(env_cfg, len(names), device)
    base = env.unwrapped
    command = base.command_manager.get_term('motion')
    max_reward = base.step_dt * sum(x.weight for x in env_cfg.rewards.values() if x.weight > 0)
    wm = build_world_model(config, env, device)
    rep = wm.representation
    actor = build_actor(config, wm, device).eval()
    actor.set_slot_mix({'motion': 1.0})
    spec = next(spec for spec in actor.task_specs if spec.name == 'motion')
    ids = torch.arange(len(names), device=device)
    output.mkdir(parents=True, exist_ok=True)
    snapshots = sorted(p for p in checkpoints.iterdir() if p.is_dir() and p.name.isdecimal())
    preferred = ('dance1_subject1', 'run1_subject5', 'walk1_subject1', 'fallAndGetUp1_subject1')
    demo_ids = [names.index(name) for name in preferred if name in names]
    if not demo_ids:
        demo_ids = list(range(min(4, len(names))))
    demo_index = torch.tensor(demo_ids, device=device)
    for checkpoint in snapshots:
        destination = output / f'{checkpoint.name}.json'
        record_demo = checkpoint == snapshots[-1]
        if destination.exists() and (not record_demo or (output / 'replay.npz').exists()):
            continue
        print(f'Evaluating checkpoint {checkpoint.name}', flush=True)
        actor.load_state_dict(torch.load(checkpoint / 'actor.pt', map_location=device))
        wm.load_bundle(torch.load(checkpoint / 'world_model.pt', map_location=device))
        base.reset(seed=1234)
        for i, frame in enumerate(starts):
            command.reset_to_frame(ids[i:i + 1], int(frame))
        base.scene.write_data_to_sim()
        base.sim.forward()
        command.update_relative_body_poses()
        base.sim.sense()
        obs = env.get_observations()
        sim_ctx = wm.sim_context.read(base)
        alive = torch.ones_like(ids, dtype=torch.bool)
        failed = torch.zeros_like(alive)
        steps = torch.zeros_like(ids)
        returns = torch.zeros(len(names), device=device)
        history = None
        robot_frames, reference_frames = [], []
        for t in range(int(max(ends - starts))):
            state = obs['full_state']
            if record_demo and t < 350 and t % 2 == 0:
                motion = command.motion
                frames = command.time_steps[demo_index]
                robot_frames.append(state[demo_index, :7 + env.num_actions].clone())
                reference_frames.append(torch.cat((motion.root_pos_w[frames], motion.root_quat_w[frames],
                                                   motion.joint_pos[frames]), dim=-1))
            aux = rep.extract_aux_state(state)
            sensor = rep.compute_actor_sensor(rep.represent(state), sim_ctx, aux_state=aux,
                                              sim_actor_obs=obs['actor'], noisy=False)
            if history is None:
                history = sensor[:, None].repeat(1, config.history_length, 1)
            else:
                history = torch.cat((history[:, 1:], sensor[:, None]), dim=1)
            goal = spec.extract_training_goal(command.motion, command.time_steps, aux)
            action = actor(build_actor_obs_td({'motion': goal}, history))
            obs, reward, done, extras = env.step(action)
            timeouts = extras['time_outs'].bool()
            returns += torch.where(alive, reward, 0)
            steps += alive.long()
            failed |= alive & done.bool() & ~timeouts
            alive &= ~done.bool() & (steps < lengths)
            if not alive.any():
                break
        scores = (returns / (max_reward * lengths)).tolist()
        if not np.isfinite(scores).all():
            raise ValueError(f'Nonfinite return for {checkpoint.name}')
        clips = [{'motion': name, 'reference_frames': int(length), 'simulated_steps': n,
                  'failed': fail, 'normalized_return': score}
                 for name, length, n, fail, score in zip(names, ends - starts, steps.tolist(), failed.tolist(), scores, strict=True)]
        if any(not row['failed'] and row['simulated_steps'] != row['reference_frames'] for row in clips):
            raise RuntimeError('A motion timed out before its final reference frame')
        if record_demo:
            np.savez_compressed(output / 'replay.npz', names=[names[i] for i in demo_ids], fps=25,
                                joint_names=list(command.robot.joint_names),
                                policy=torch.stack(robot_frames, dim=1).cpu().numpy(),
                                reference=torch.stack(reference_frames, dim=1).cpu().numpy(),
                                lengths=[min(len(robot_frames), (clips[i]['simulated_steps'] + 1) // 2) for i in demo_ids],
                                normalized_returns=[scores[i] for i in demo_ids])
        stats = json.loads((checkpoint / 'metadata.json').read_text())
        stats.update(mean_return=float(np.mean(scores)), frame_weighted_return=float(np.average(scores, weights=ends - starts)),
                     failures=sum(failed.tolist()), clips=clips)
        with (output / f'{checkpoint.name}.csv').open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(clips[0]))
            writer.writeheader()
            writer.writerows(clips)
        temporary = destination.with_suffix('.tmp')
        temporary.write_text(json.dumps(stats, indent=2))
        temporary.replace(destination)
        print(checkpoint.name, stats['mean_return'], stats['failures'], flush=True)
    env.close()
    summaries = [json.loads(path.read_text()) for path in sorted(output.glob('[0-9]*.json'))]
    if not summaries:
        raise RuntimeError('No checkpoints were evaluated')
    columns = ('iteration', 'train_seconds', 'mean_return', 'frame_weighted_return', 'failures')
    with (output / 'checkpoint_summary.csv').open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(summaries)
    latest = summaries[-1]
    best = max(summaries, key=lambda x: x['mean_return'])
    at_reference = min(summaries, key=lambda x: abs(x['train_seconds'] - 4320))
    reached = next((x for x in summaries if x['mean_return'] >= 0.82), None)
    report = [
        '# SuperMimic 在 LAFAN1 上的复现结果', '',
        '在训练使用的 40 条动作上衡量跟踪覆盖率。评估从各动作首帧开始，使用确定性策略、固定足部摩擦系数 1.0、无观测噪声和域随机化。归一化回报以片段完整长度的最大可能回报为分母。', '',
        '| 检查点 | 迭代 | 训练小时 | 平均归一化回报 | 失败数 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for label, stats in [('接近论文 1.2 小时', at_reference), ('最佳', best), ('最终', latest)]:
        report.append(f"| {label} | {stats['iteration']:,} | {stats['train_seconds']/3600:.3f} | {stats['mean_return']:.4f} | {stats['failures']}/40 |")
    if reached:
        report += ['', f"首次在已评估检查点达到论文的 0.82 参考值时，训练用时 {reached['train_seconds']/3600:.3f} 小时。"]
    else:
        report += ['', '已评估的检查点均未达到论文的 0.82 参考值。']
    report += ['', '[全部检查点](checkpoint_summary.csv) · '
               f"[最终检查点的逐动作成绩]({latest['iteration']:09d}.csv)", '']
    (output / 'report.md').write_text('\n'.join(report), encoding='utf-8')


if __name__ == '__main__':
    evaluate(*(Path(arg) for arg in sys.argv[1:]))
