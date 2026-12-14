"""Deterministic actors and checkpoint interchange with RSL-RL 2.3.3."""
import torch
from torch import nn
from rsl_rl.modules import EmpiricalNormalization


def mlp(n):
    return nn.Sequential(nn.Linear(n, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                         nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 29))


def load_actor(path, n, device):
    data = torch.load(path, map_location=device, weights_only=False)
    if "model_state_dict" not in data:
        raise ValueError("Expected a PPO checkpoint")
    state = {k[6:]: v for k, v in data["model_state_dict"].items() if k.startswith("actor.")}
    if state["0.weight"].shape[1] != n:
        raise ValueError(f"Wrong PPO role or observation width, expected {n}")
    actor = mlp(n).to(device)
    actor.load_state_dict(state, strict=True)
    return actor.requires_grad_(False).eval()


class DepthStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = EmpiricalNormalization(480)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(), nn.Flatten(),
        )
        self.head = mlp(480 + 32 * 5 * 8)

    def forward(self, proprio, depth):
        features = self.cnn(depth.reshape(proprio.shape[0], 3, 38, 64))
        return self.head(torch.cat((self.norm(proprio), features), dim=1))


class Mirror:
    """G1 sagittal reflection for term-major histories, using simulator joint order."""
    def __init__(self, names, device):
        def opposite(name):
            if name.startswith("left_"):
                return "right_" + name[5:]
            if name.startswith("right_"):
                return "left_" + name[6:]
            return name
        self.idx = torch.tensor([names.index(opposite(n)) for n in names], device=device)
        self.sign = torch.tensor([-1. if "roll" in n or "yaw" in n else 1. for n in names], device=device)
        self.axes = torch.tensor([[-1., 1., -1.], [1., -1., 1.], [1., -1., -1.]], device=device)

    def joints(self, x):
        return x[..., self.idx] * self.sign

    def __call__(self, p, d, target):
        axes = p[:, :45].reshape(-1, 3, 5, 3) * self.axes[:, None, :]
        q = self.joints(p[:, 45:].reshape(-1, 3, 5, 29))
        pm = torch.cat((axes.flatten(1), q.flatten(1)), 1)
        dm = d.reshape(-1, 3, 38, 64).flip(-1).flatten(1)
        return pm, dm, self.joints(target)
