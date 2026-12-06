# Does Learning from Failure Survive a Small Model?

**Self-judged labels and controlled label noise in ReasoningBank memory with a 4-bit Llama-3.1-8B agent on ALFWorld**

Author: **Fatima Naim** (fatima.naim1015@gmail.com)
COE549 Advanced Large Language Models, Final Project, December 2026

This repository reimplements **ReasoningBank** (Ouyang et al., ICLR 2026), a memory method in which an LLM agent judges its own trajectories as successes or failures and distils up to three reusable strategy items from each, and tests it with a small open model. Because ALFWorld reports the true outcome of every task, the self-judge can be replaced by the true (oracle) label or by an oracle label flipped at a controlled rate. This isolates how much the method depends on the accuracy of its outcome labels.

## Main results

60 ALFWorld `valid_unseen` tasks (10 per task type), Llama-3.1-8B-Instruct (Ollama, 4-bit), max 30 steps, one run per configuration.

| ID | Configuration | Labels | Success (%) | Steps | Tokens / task |
|---|---|---|---|---|---|
| E1 | No memory | – | 43.3 | 23.6 | 26.8k |
| E2 | Raw trajectories (Synapse-style) | self-judge | 38.3 | 23.5 | 43.4k |
| E3 | ReasoningBank, successes only | self-judge | 43.3 | 23.2 | 34.5k |
| E4 | ReasoningBank | self-judge | 41.7 | 23.8 | 37.9k |
| E5 | ReasoningBank | oracle | **45.0** | **22.6** | 33.4k |
| E6 | ReasoningBank | oracle, flipped p=0.2 | 43.3 | 23.8 | 35.6k |
| E6 | ReasoningBank | oracle, flipped p=0.4 | 30.0 | 25.4 | 37.5k |
| E7 | ReasoningBank, cross-type retrieval | self-judge | 43.3 | 24.1 | 38.5k |

Findings:
- With self-judged labels, ReasoningBank does not outperform the memory-free agent at this scale (41.7% vs. 43.3%).
- The 8B self-judge is pessimistic: pooled over four runs it recognises 48% of real successes (95% CI 38–58%), while 80% of its "success" verdicts are correct.
- Success is highest with oracle labels and lowest with the noisiest labels (trend test over noise levels, one-sided p = 0.046).
- With 60 tasks the 95% interval on each success rate is about ±12 points, so individual pairwise differences are not statistically significant.

Full tables, including per-type results and label accuracy/precision/recall, are in [`results/all_results.md`](results/all_results.md).

## Repository layout

```
rbank/
  agent.py          ReAct agent loop, LLM-as-a-judge, memory extraction
  memory.py         memory bank, query-to-query retrieval (bge-small), memory items
  pipeline.py       streaming loop: retrieve -> act -> judge -> extract -> consolidate; label modes
  prompts.py        agent, judge and extraction prompts
  llm.py            backends: ollama, openai-compatible, hf (bitsandbytes), vllm, mock
  env_alfworld.py   ALFWorld wrapper
run_experiment.py   command-line entry point
analyze.py          builds the summary and per-type tables from runs/
tests/test_offline.py  offline test with a mock environment and model
kaggle_setup.sh     Kaggle (2x T4) setup: ALFWorld, Ollama, one server per GPU
setup_mac.sh        Apple Silicon setup via Ollama
Modelfile           llama3.1:8b with an 8,192-token context window
results/            final result tables
```

## Configurations

| Flag | Meaning |
|---|---|
| `--memory none / trajectory / success_only / full` | E1 / E2 / E3 / E4 |
| `--label llm` | self-judge (paper setting) |
| `--label oracle` | true environment outcome (E5) |
| `--label noisy:0.2` | oracle label flipped with probability 0.2 (E6) |
| `--cross_type` | retrieve only memories from other task types (E7) |

Settings follow the paper: top-1 retrieval, judge temperature 0, extraction temperature 1.0, at most 3 items per trajectory, append-only memory, agent temperature 0.7, 30 steps. The agent prompt additionally lists places already visited and includes one worked example, for all configurations.

## Reproducing

On Kaggle (GPU T4 x2, internet on):

```bash
bash kaggle_setup.sh
export ALFWORLD_DATA=/kaggle/working/alfworld_data
python run_experiment.py --name E4_reasoningbank --memory full --label llm \
  --per_type_cap 10 --max_tasks 60 --max_steps 30 \
  --backend ollama --model llama8b-8k --base_url http://127.0.0.1:11434/v1
python analyze.py --runs runs --out results
```

Change `--memory`, `--label` and `--cross_type` as in the table above. Each 60-task run takes about 90 minutes on one T4. Run `python tests/test_offline.py` to check the pipeline without a GPU.

## Reference

S. Ouyang et al., "ReasoningBank: Scaling agent self-evolving with reasoning memory," in *ICLR*, 2026. arXiv:2509.25140.

## License

MIT, © 2026 Fatima Naim. See [LICENSE](LICENSE).
