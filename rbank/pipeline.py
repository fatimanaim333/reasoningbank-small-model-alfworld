"""Streaming test-time learning loop: for each task, retrieve -> act -> judge -> extract -> consolidate.

Memory modes
  none          : plain ReAct agent (no memory)                       -> lower baseline
  trajectory    : store raw successful trajectories (Synapse-style)    -> raw-trajectory baseline
  success_only  : ReasoningBank, but only judged-successful experiences -> paper's ablation
  full          : ReasoningBank, successes + failures                  -> the paper's method

Label (judge) modes  — our novelty axis
  llm           : self-judgment by the same small model (paper's setting)
  oracle        : true environment reward (upper bound; isolates judge error)
  noisy:<p>     : oracle label flipped with probability p (controlled label noise)
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from typing import Optional

from .agent import run_episode, judge, extract
from .env_alfworld import task_type_of
from .memory import Experience, MemoryBank, render_memories


@dataclass
class RunConfig:
    name: str
    memory_mode: str = "full"
    label_mode: str = "llm"
    top_k: int = 1
    cross_type: bool = False       # retrieve only memories from OTHER task types (transfer test)
    max_steps: int = 40
    temperature: float = 0.7
    max_tasks: Optional[int] = None
    per_type_cap: Optional[int] = None
    seed: int = 0
    out_dir: str = "runs"


def get_label(cfg: RunConfig, llm, traj, rng: random.Random) -> str:
    true = "success" if traj.won else "failure"
    if cfg.label_mode == "oracle":
        return true
    if cfg.label_mode.startswith("noisy:"):
        p = float(cfg.label_mode.split(":")[1])
        return ("failure" if true == "success" else "success") if rng.random() < p else true
    return judge(llm, traj)


def select_gamefiles(gamefiles, cfg: RunConfig):
    out, per = [], {}
    for g in gamefiles:
        t = task_type_of(g)
        if cfg.per_type_cap and per.get(t, 0) >= cfg.per_type_cap:
            continue
        per[t] = per.get(t, 0) + 1
        out.append(g)
    # fixed, seeded interleaving so every config sees the same task stream
    random.Random(1234).shuffle(out)
    return out[: cfg.max_tasks] if cfg.max_tasks else out


def run(cfg: RunConfig, env, llm, embedder, log=print):
    rdir = os.path.join(cfg.out_dir, cfg.name)
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, "config.json"), "w") as f:
        json.dump(cfg.__dict__, f, indent=2)
    res_path = os.path.join(rdir, "results.jsonl")
    bank = MemoryBank(embedder, path=os.path.join(rdir, "memory.jsonl"))

    done = set()
    if os.path.exists(res_path):
        with open(res_path) as f:
            done = {json.loads(l)["gamefile"] for l in f if l.strip()}
    rng = random.Random(cfg.seed)
    games = select_gamefiles(env.gamefiles, cfg)
    log(f"[{cfg.name}] {len(games)} tasks, {len(done)} already done, memory={len(bank)} experiences")

    for i, gf in enumerate(games):
        if gf in done:
            rng.random()  # keep noise stream aligned on resume
            continue
        t0 = time.time()
        u0 = llm.usage()
        ttype = task_type_of(gf)

        retrieved = []
        if cfg.memory_mode != "none":
            # need the task text for retrieval: peek via reset (cheap), then run_episode resets again
            task, _, _ = env.reset(gf)
            retrieved = bank.retrieve(task, k=cfg.top_k, exclude_type=ttype if cfg.cross_type else None)
        mem_text = render_memories(retrieved)

        traj = run_episode(env, llm, gf, memory_text=mem_text, max_steps=cfg.max_steps, temperature=cfg.temperature)
        u1 = llm.usage()

        label, n_new = None, 0
        if cfg.memory_mode != "none":
            label = get_label(cfg, llm, traj, rng)
            if cfg.memory_mode == "trajectory":
                if label == "success":
                    bank.add(Experience(len(bank), traj.task, ttype, label, raw=traj.compact()))
                    n_new = 1
            elif cfg.memory_mode == "full" or label == "success":
                items = extract(llm, traj, label)
                if items:
                    bank.add(Experience(len(bank), traj.task, ttype, label, items))
                    n_new = len(items)
        u2 = llm.usage()

        rec = {
            "i": i, "gamefile": gf, "task_type": ttype, "task": traj.task,
            "won": traj.won, "label": label, "steps": len(traj.steps),
            "retrieved": [e.idx for e in retrieved], "retrieved_labels": [e.label for e in retrieved],
            "n_new_items": n_new, "bank_experiences": len(bank), "bank_items": bank.n_items(),
            "agent_tokens": (u1["prompt_tokens"] - u0["prompt_tokens"]) + (u1["completion_tokens"] - u0["completion_tokens"]),
            "memory_tokens": (u2["prompt_tokens"] - u1["prompt_tokens"]) + (u2["completion_tokens"] - u1["completion_tokens"]),
            "seconds": round(time.time() - t0, 1),
        }
        with open(res_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        with open(os.path.join(rdir, "trajectories.jsonl"), "a") as f:
            f.write(json.dumps({"i": i, "task": traj.task, "won": traj.won, "label": label,
                                "steps": [[s.thought, s.action, s.obs] for s in traj.steps]}) + "\n")
        log(f"[{cfg.name}] {i+1}/{len(games)} {ttype:8s} won={traj.won!s:5s} label={label} steps={len(traj.steps)} "
            f"bank={len(bank)} ({rec['seconds']}s)")
    return res_path
