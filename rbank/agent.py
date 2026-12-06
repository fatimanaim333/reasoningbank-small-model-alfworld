"""ReAct-style agent loop, LLM-as-a-judge, and memory extraction."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple

from . import prompts as P
from .memory import MemoryItem, parse_memory_items


@dataclass
class Step:
    thought: str
    action: str
    obs: str


@dataclass
class Trajectory:
    task: str
    init_obs: str
    steps: List[Step] = field(default_factory=list)
    won: bool = False

    def render(self, max_steps: int | None = None) -> str:
        steps = self.steps if max_steps is None else self.steps[-max_steps:]
        return "\n".join(f"[{i+1}] Thought: {s.thought}\n    Action: {s.action}\n    Obs: {s.obs}" for i, s in enumerate(steps))

    def compact(self) -> str:  # for the trajectory-exemplar baseline (actions + obs only)
        return "\n".join(f"> {s.action}\n{s.obs}" for s in self.steps)


ACTION_RE = re.compile(r"Action\s*:\s*(.+)", re.I)
THOUGHT_RE = re.compile(r"Thought\s*:\s*(.+?)(?=\n\s*Action\s*:|\Z)", re.I | re.S)


def parse_response(text: str, admissible: List[str]) -> Tuple[str, str]:
    m = ACTION_RE.search(text)
    action = (m.group(1).strip().splitlines()[0] if m else text.strip().splitlines()[-1] if text.strip() else "look")
    action = action.strip().strip("`\"'.").strip()
    tm = THOUGHT_RE.search(text)
    thought = tm.group(1).strip() if tm else ""
    if admissible and action not in admissible:
        # light normalisation: case / whitespace; otherwise send as-is (env replies "Nothing happens.")
        low = {a.lower(): a for a in admissible}
        action = low.get(" ".join(action.lower().split()), action)
    return thought, action


def run_episode(env, llm, gamefile: str, memory_text: str = "", max_steps: int = 40,
                temperature: float = 0.7, history_window: int = 12) -> Trajectory:
    task, init_obs, admissible = env.reset(gamefile)
    system = P.AGENT_SYSTEM + (P.MEMORY_BLOCK.format(memories=memory_text) if memory_text else "")
    traj = Trajectory(task=task, init_obs=init_obs)
    obs = init_obs
    for _ in range(max_steps):
        hist = "\n".join(f"> {s.action}\n{s.obs}" for s in traj.steps[-history_window:]) or "(none)"
        visited = list(dict.fromkeys(s.action[6:] for s in traj.steps if s.action.startswith("go to ")))
        user = P.AGENT_USER.format(task=task, init_obs=init_obs, history=hist, obs=obs,
                                   visited=", ".join(visited) or "(none)",
                                   admissible="\n".join(admissible))
        resp = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                        temperature=temperature, max_tokens=128)
        thought, action = parse_response(resp, admissible)
        obs, won, done, admissible = env.step(action)
        traj.steps.append(Step(thought, action, obs))
        if won:
            traj.won = True
        if done or won:
            break
    return traj


STATUS_RE = re.compile(r"Status\s*:\s*\**\s*(success|failure)", re.I)


def judge(llm, traj: Trajectory) -> str:
    final = traj.steps[-1].obs if traj.steps else traj.init_obs
    out = llm.chat([{"role": "system", "content": P.JUDGE_SYSTEM},
                    {"role": "user", "content": P.JUDGE_USER.format(task=traj.task, trajectory=traj.render(max_steps=25),
                                                                     final_obs=final)}],
                   temperature=0.0, max_tokens=200)
    m = STATUS_RE.search(out)
    if m:
        return m.group(1).lower()
    return "success" if "success" in out.lower() and "failure" not in out.lower() else "failure"


def extract(llm, traj: Trajectory, label: str) -> List[MemoryItem]:
    tmpl = P.EXTRACT_SUCCESS if label == "success" else P.EXTRACT_FAILURE
    out = llm.chat([{"role": "system", "content": P.EXTRACT_SYSTEM},
                    {"role": "user", "content": tmpl.format(task=traj.task, trajectory=traj.render(max_steps=25))}],
                   temperature=1.0, max_tokens=400)
    return parse_memory_items(out)
