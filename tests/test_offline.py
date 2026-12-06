"""Offline end-to-end test with a mock env + mock LLM. Run: python -I tests/test_offline.py (from project root)."""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rbank.env_alfworld import MockEnv
from rbank.llm import MockLLM
from rbank.memory import HashEmbedder, parse_memory_items
from rbank.pipeline import RunConfig, run
from rbank.agent import parse_response

MEM = """# Memory Item
## Title Use the fridge to cool
## Description Cooling requires the fridge.
## Content Go to the fridge, cool the object, then place it.
# Memory Item
## Title Verify the goal
## Description Check every requirement.
## Content Re-read the task before the final action."""


def fake(messages):
    sys_ = messages[0]["content"]
    user = messages[-1]["content"]
    if "strict evaluator" in sys_:
        return "Thoughts: looks done.\nStatus: success" if "You did it" in user else "Thoughts: no.\nStatus: failure"
    if sys_.startswith("You distill reusable"):
        return MEM
    # agent: succeed only if a memory is present (shows memory matters)
    if "lessons distilled" in sys_:
        return "Thought: I remember this.\nAction: put apple in fridge"
    return "Thought: explore.\nAction: look"


def main():
    assert len(parse_memory_items(MEM)) == 2
    assert parse_response("Thought: x\nAction: Go To Fridge 1", ["go to fridge 1"])[1] == "go to fridge 1"
    out = "/tmp/rbank_test_runs"
    shutil.rmtree(out, ignore_errors=True)
    for mode, label in [("none", "llm"), ("full", "llm"), ("success_only", "oracle"), ("trajectory", "noisy:0.5"),
                        ("full", "oracle")]:
        cfg = RunConfig(f"{mode}_{label}", mode, label, max_steps=3, out_dir=out)
        p = run(cfg, MockEnv(6), MockLLM(fake), HashEmbedder(), log=lambda *a: None)
        rows = [l for l in open(p)]
        assert len(rows) == 6, (mode, len(rows))
    import json
    won = [json.loads(l)["won"] for l in open(f"{out}/full_llm/results.jsonl")]
    assert won == [False] + [True] * 5, won  # memory from task 1 helps tasks 2-6
    won = [json.loads(l)["won"] for l in open(f"{out}/none_llm/results.jsonl")]
    assert not any(won)
    # resume: re-running must not duplicate
    cfg = RunConfig("full_llm", "full", "llm", max_steps=3, out_dir=out)
    run(cfg, MockEnv(6), MockLLM(fake), HashEmbedder(), log=lambda *a: None)
    assert len(open(f"{out}/full_llm/results.jsonl").readlines()) == 6
    print("all offline tests passed")


if __name__ == "__main__":
    main()
