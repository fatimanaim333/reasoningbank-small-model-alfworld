"""Thin ALFWorld wrapper: one TextWorld env per game file, so task order is fixed and runs can resume.

Setup (Colab/Kaggle):
    pip install alfworld
    export ALFWORLD_DATA=~/alfworld_data ; alfworld-download
    wget https://raw.githubusercontent.com/alfworld/alfworld/master/configs/base_config.yaml
"""
from __future__ import annotations

import os
from typing import List, Tuple

TASK_TYPES = [
    "pick_and_place_simple",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_two_obj_and_place",
]
SHORT = {"pick_and_place_simple": "put", "look_at_obj_in_light": "examine", "pick_clean_then_place_in_recep": "clean",
         "pick_heat_then_place_in_recep": "heat", "pick_cool_then_place_in_recep": "cool",
         "pick_two_obj_and_place": "puttwo"}


def task_type_of(gamefile: str) -> str:
    for t in TASK_TYPES:
        if t in gamefile:
            return SHORT[t]
    return "unknown"


def _expand(cfg):
    if isinstance(cfg, dict):
        return {k: _expand(v) for k, v in cfg.items()}
    if isinstance(cfg, str):
        return os.path.expanduser(os.path.expandvars(cfg))
    return cfg


class ALFWorld:
    def __init__(self, config_path: str, split: str = "eval_out_of_distribution", max_steps: int = 40):
        import yaml
        try:  # alfworld >= 0.4: classes are loaded lazily through get_environment
            from alfworld.agents.environment import get_environment
            AlfredTWEnv = get_environment("AlfredTWEnv")
        except ImportError:  # older alfworld
            from alfworld.agents.environment import AlfredTWEnv

        if not os.environ.get("ALFWORLD_DATA"):  # fall back to the usual download locations
            for cand in ("~/alfworld_data", "~/.cache/alfworld"):
                if os.path.isdir(os.path.expanduser(cand)):
                    os.environ["ALFWORLD_DATA"] = os.path.expanduser(cand)
                    break
        with open(config_path) as f:
            cfg = _expand(yaml.safe_load(f))
        for key in ("rl", "dagger"):  # alfworld reads the step cap from one of these, depending on training_method
            cfg.setdefault(key, {}).setdefault("training", {})["max_nb_steps_per_episode"] = max_steps + 5
        self.tw = AlfredTWEnv(cfg, train_eval=split)
        self.gamefiles: List[str] = sorted(self.tw.game_files)
        self.env = None

    def reset(self, gamefile: str) -> Tuple[str, str, List[str]]:
        """Returns (task, initial observation, admissible actions)."""
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
        self.tw.game_files = [gamefile]
        self.tw.num_games = 1
        self.env = self.tw.init_env(batch_size=1)
        obs, info = self.env.reset()
        text = obs[0]
        parts = text.split("\n\n")
        body = "\n\n".join(parts[1:]) if parts[0].startswith("-=") else text
        task = body.split("Your task is to:")[-1].strip().rstrip(".")
        init_obs = body.split("Your task is to:")[0].strip()
        return task, init_obs, list(info["admissible_commands"][0])

    def step(self, action: str) -> Tuple[str, bool, bool, List[str]]:
        obs, scores, dones, info = self.env.step([action])
        return obs[0], bool(info["won"][0]), bool(dones[0]), list(info["admissible_commands"][0])


class MockEnv:
    """Toy env for offline tests: task succeeds when the agent issues the goal action."""

    def __init__(self, n: int = 6):
        self.gamefiles = [f"/fake/{TASK_TYPES[i % 6]}-Obj-{i}/game.tw-pddl" for i in range(n)]

    def reset(self, gamefile):
        self.goal = "put apple in fridge"
        self.t = 0
        return "put a cool apple in fridge", "You are in a kitchen.", ["go to fridge 1", self.goal, "look"]

    def step(self, action):
        self.t += 1
        won = action == self.goal
        return ("You did it." if won else "Nothing happens."), won, won, ["go to fridge 1", self.goal, "look"]
