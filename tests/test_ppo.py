"""Exercise both PPO roles on synthetic transitions with the real runner."""
import ast
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import torch
from rsl_rl.runners import OnPolicyRunner
from g1_rl_lab.models import load_actor


class Env:
    num_actions = 29
    num_envs = 4
    device = "cpu"

    def __init__(self, n):
        self.n = n

    def get_observations(self):
        p = torch.randn(4, self.n)
        return p, {"observations": {"policy": p, "critic": torch.randn(4, 286)}}

    def step(self, action):
        p, info = self.get_observations()
        return p, torch.rand(4), torch.zeros(4, dtype=torch.long), info


def config():
    src = Path(__file__).resolve().parents[1] / "source/g1_rl_lab/g1_rl_lab/ppo.py"
    base = next(t for t in ast.parse(src.read_text()).body if isinstance(t, ast.ClassDef))
    out = {}
    for item in base.body:
        if not isinstance(item, ast.Assign):
            continue
        value = item.value
        out[item.targets[0].id] = ({k.arg: ast.literal_eval(k.value) for k in value.keywords}
                                   if isinstance(value, ast.Call) else ast.literal_eval(value))
    out["policy"]["class_name"] = "ActorCritic"
    out["algorithm"]["class_name"] = "PPO"
    return out


class PPO(unittest.TestCase):
    def test_runner(self):
        torch.set_num_threads(2)
        for n in [480, 286]:
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                runner = OnPolicyRunner(Env(n), config(), log_dir=tmp, device="cpu")
                runner.learn(1)
                actor = load_actor(Path(tmp) / "model_0.pt", n, "cpu")
                x = torch.randn(4, n)
                torch.testing.assert_close(actor(x), runner.get_inference_policy()(x))
                runner.writer.close()
                resumed = OnPolicyRunner(Env(n), config(), log_dir=tmp, device="cpu")
                resumed.load(str(Path(tmp) / "model_0.pt"))
                resumed.current_learning_iteration += 1
                resumed.learn(1)
                self.assertTrue((Path(tmp) / "model_1.pt").is_file())
                resumed.writer.close()
