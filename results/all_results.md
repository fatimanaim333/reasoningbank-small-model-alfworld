# ReasoningBank on ALFWorld: all results (Llama-3.1-8B, 4-bit via Ollama; Kaggle 2x T4; 60 tasks = 10 per type; max 30 steps)

# Batch 1 (Kaggle Version 4, ran 5603 s), Llama-3.1-8B via Ollama, ALFWorld valid_unseen, 60 tasks (10/type), max 30 steps
| run | n | SR% | SR_95ci | steps_all | steps_succ | agent_tok/task | mem_tok/task | bank_items | label_acc% | label_prec% | label_rec% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1_no_memory | 60 | 43.3 | 12.5 | 23.6 | 15.2 | 26776.3 | 0.0 | 0 |  |  |  |
| E4_reasoningbank | 60 | 41.7 | 12.5 | 23.8 | 15.2 | 33803.7 | 4119.1 | 178 | 76.7 | 92.3 | 48.0 |

| run | clean | cool | examine | heat | put | puttwo |
|---|---|---|---|---|---|---|
| E1_no_memory | 50.0 | 20.0 | 90.0 | 20.0 | 80.0 | 0.0 |
| E4_reasoningbank | 60.0 | 50.0 | 60.0 | 20.0 | 60.0 | 0.0 |

# Batch 2 (Kaggle Version 5, ran 5504 s)
| run | n | SR% | SR_95ci | steps_all | steps_succ | agent_tok/task | mem_tok/task | bank_items | label_acc% | label_prec% | label_rec% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E3_success_only | 60 | 43.3 | 12.5 | 23.2 | 14.3 | 31998.2 | 2496.1 | 51 | 71.7 | 76.5 | 50.0 |
| E5_oracle | 60 | 45.0 | 12.6 | 22.6 | 13.7 | 31329.0 | 2084.8 | 174 | 100.0 | 100.0 | 100.0 |

| run | clean | cool | examine | heat | put | puttwo |
|---|---|---|---|---|---|---|
| E3_success_only | 50.0 | 50.0 | 70.0 | 10.0 | 80.0 | 0.0 |
| E5_oracle | 80.0 | 40.0 | 50.0 | 40.0 | 60.0 | 0.0 |

# Batch 3 (Kaggle Version 6, experiments done at 5342 s)
| run | n | SR% | SR_95ci | steps_all | steps_succ | agent_tok/task | mem_tok/task | bank_items | label_acc% | label_prec% | label_rec% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E6_noise0.2 | 60 | 43.3 | 12.5 | 23.8 | 15.6 | 33380.1 | 2171.1 | 170 | 90.0 | 91.7 | 84.6 |
| E6_noise0.4 | 60 | 30.0 | 11.6 | 25.4 | 14.5 | 35248.5 | 2235.7 | 176 | 71.7 | 52.6 | 55.6 |

| run | clean | cool | examine | heat | put | puttwo |
|---|---|---|---|---|---|---|
| E6_noise0.2 | 70.0 | 30.0 | 50.0 | 30.0 | 80.0 | 0.0 |
| E6_noise0.4 | 20.0 | 20.0 | 50.0 | 20.0 | 70.0 | 0.0 |

# Batch 4 (Kaggle Version 7, ran 5762 s)
| run | n | SR% | SR_95ci | steps_all | steps_succ | agent_tok/task | mem_tok/task | bank_items | label_acc% | label_prec% | label_rec% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E2_trajectory | 60 | 38.3 | 12.3 | 23.5 | 13.0 | 41481.6 | 1870.8 | 14 | 75.0 | 78.6 | 47.8 |
| E7_crosstype | 60 | 43.3 | 12.5 | 24.1 | 16.3 | 34337.6 | 4190.6 | 176 | 70.0 | 75.0 | 46.2 |

| run | clean | cool | examine | heat | put | puttwo |
|---|---|---|---|---|---|---|
| E2_trajectory | 40.0 | 50.0 | 60.0 | 20.0 | 60.0 | 0.0 |
| E7_crosstype | 60.0 | 30.0 | 90.0 | 20.0 | 60.0 | 0.0 |

