"""Online imitation with per-environment teacher mixing and mirrored samples."""
import torch
from torch.utils.tensorboard import SummaryWriter
from .models import DepthStudent, Mirror, load_actor


def update(model, opt, samples, mirror, batch_size=512):
    p, d, y = [torch.cat(items) for items in zip(*samples)]
    model.train()
    losses = []
    for _ in range(2):
        for ids in torch.randperm(len(p), device=p.device).split(batch_size):
            batch = p[ids], d[ids], y[ids]
            if mirror is not None:
                batch = tuple(torch.cat(pair) for pair in zip(batch, mirror(*batch)))
            x, frames, target = batch
            loss = torch.nn.functional.mse_loss(model(x, frames), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
    return torch.stack(losses).mean().item()


def train_student(env, args, log):
    device = env.device
    p, info = env.get_observations()
    obs = info["observations"]
    names = list(env.unwrapped.scene["robot"].joint_names)
    teacher = load_actor(args.teacher_checkpoint, obs["teacher"].shape[1], device)
    model = DepthStudent().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    mirror = None if args.no_mirror else Mirror(names, device)
    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        if ck["joints"] != names:
            raise ValueError("Student joint order mismatch")
        model.load_state_dict(ck["student"])
        opt.load_state_dict(ck["optimizer"])
        start = ck["iteration"]
    with SummaryWriter(str(log)) as writer:
        for i in range(start, start + args.max_iterations):
            beta = max(0., 1. - i / max(1, args.mix_steps)) if args.mix_steps else 0.
            samples, rewards = [], []
            model.eval()
            with torch.no_grad():
                for _ in range(24):
                    d = obs["depth"]
                    target = teacher(obs["teacher"])
                    samples.append((p.clone(), d.clone(), target.clone()))
                    use_teacher = torch.rand(len(p), 1, device=device) < beta
                    act = torch.where(use_teacher, target, model(p, d))
                    p, reward, _, info = env.step(act)
                    rewards.append(reward.mean())
                    obs = info["observations"]
            loss = update(model, opt, samples, mirror)
            r = torch.stack(rewards).mean().item()
            terrain = getattr(env.unwrapped.scene, "terrain", None)
            if terrain is not None:
                writer.add_scalar("Curriculum/terrain_levels", terrain.terrain_levels.float().mean().item(), i)
            writer.add_scalar("Loss/imitation_mse", loss, i)
            writer.add_scalar("Train/teacher_probability", beta, i)
            writer.add_scalar("Train/step_reward", r, i)
            print(f"Iteration {i+1}  MSE {loss:.6f}  teacher {beta:.3f}  reward {r:.5f}", flush=True)
            if (i+1) % 100 == 0 or i+1 == start + args.max_iterations:
                torch.save(dict(student=model.state_dict(), optimizer=opt.state_dict(),
                                iteration=i+1, joints=names, teacher=str(args.teacher_checkpoint)),
                           log / f"student_{i+1}.pt")
