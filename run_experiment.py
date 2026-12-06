"""Run one or more experiment configs.

Examples
  # smoke test: 3 tasks, small model
  python run_experiment.py --preset smoke --backend ollama --model llama8b-8k

  # main table (E1-E4) on the 60-task subset
  python run_experiment.py --preset main --backend ollama --model llama8b-8k

  # novelty: label-noise sweep (E5)
  python run_experiment.py --preset noise --backend ollama --model llama8b-8k

  # MacBook (Apple Silicon) via Ollama
  python run_experiment.py --preset main --backend ollama --model llama8b-8k

  # one custom config
  python run_experiment.py --name rb_k3 --memory full --label llm --top_k 3
"""
import argparse

from rbank.llm import make_llm
from rbank.pipeline import RunConfig, run

SUBSET = dict(per_type_cap=10, max_tasks=60)  # 10 tasks x 6 types: fits a free GPU in a few sessions

PRESETS = {
    "smoke": [RunConfig("smoke", "full", "llm", max_tasks=3, max_steps=15)],
    "main": [
        RunConfig("E1_no_memory", "none", "llm", **SUBSET),
        RunConfig("E2_trajectory", "trajectory", "llm", **SUBSET),
        RunConfig("E3_success_only", "success_only", "llm", **SUBSET),
        RunConfig("E4_reasoningbank", "full", "llm", **SUBSET),
    ],
    "oracle": [RunConfig("E5_rb_oracle", "full", "oracle", **SUBSET)],
    "noise": [RunConfig(f"E6_rb_noise{p}", "full", f"noisy:{p}", **SUBSET) for p in (0.1, 0.2, 0.3)],
    "transfer": [RunConfig("E7_rb_crosstype", "full", "llm", cross_type=True, **SUBSET)],
    "topk": [RunConfig("E8_rb_k3", "full", "llm", top_k=3, **SUBSET)],
    "full134": [  # whole valid_unseen split, if you get more compute
        RunConfig("F1_no_memory", "none", "llm"),
        RunConfig("F4_reasoningbank", "full", "llm"),
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS))
    ap.add_argument("--name")
    ap.add_argument("--memory", default="full", choices=["none", "trajectory", "success_only", "full"])
    ap.add_argument("--label", default="llm")
    ap.add_argument("--top_k", type=int, default=1)
    ap.add_argument("--cross_type", action="store_true")
    ap.add_argument("--max_tasks", type=int)
    ap.add_argument("--per_type_cap", type=int)
    ap.add_argument("--max_steps", type=int, default=40)
    ap.add_argument("--backend", default="ollama", choices=["hf", "vllm", "openai", "ollama"])
    ap.add_argument("--model", default="llama8b-8k")
    ap.add_argument("--base_url", default=None, help="for --backend openai")
    ap.add_argument("--api_key_env", default="OPENAI_API_KEY")
    ap.add_argument("--min_interval_s", type=float, default=0.0, help="openai backend: seconds between calls")
    ap.add_argument("--alfworld_config", default="base_config.yaml")
    ap.add_argument("--embedder", default="BAAI/bge-small-en-v1.5", help="'hash' for no-download fallback")
    ap.add_argument("--out_dir", default="runs")
    a = ap.parse_args()

    if a.preset:
        cfgs = PRESETS[a.preset]
    else:
        assert a.name, "--name or --preset required"
        cfgs = [RunConfig(a.name, a.memory, a.label, a.top_k, a.cross_type, a.max_steps,
                          max_tasks=a.max_tasks, per_type_cap=a.per_type_cap)]
    for c in cfgs:
        c.out_dir = a.out_dir

    from rbank.env_alfworld import ALFWorld
    from rbank.memory import HashEmbedder, SentenceEmbedder

    env = ALFWorld(a.alfworld_config, max_steps=max(c.max_steps for c in cfgs))
    kw = {}
    if a.backend in ("openai", "ollama"):
        kw = dict(api_key_env=a.api_key_env, min_interval_s=a.min_interval_s)
        if a.base_url:
            kw["base_url"] = a.base_url
    llm = make_llm(a.backend, a.model, **kw)
    emb = HashEmbedder() if a.embedder == "hash" else SentenceEmbedder(a.embedder)
    for c in cfgs:
        run(c, env, llm, emb)


if __name__ == "__main__":
    main()
