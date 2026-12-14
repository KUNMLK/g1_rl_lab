import gymnasium as gym
from g1_rl_lab import TASKS

for task, role in TASKS.items():
    print(role, task, gym.spec(task).kwargs)
