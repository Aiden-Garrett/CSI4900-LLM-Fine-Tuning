# CSI 4900 Honours Project: Impacts of Fine-Tuning Methods on LLM Performance

## Training

| Script | Slurm job | Description |
|---|---|---|
| `sft.py` | `train-sft.sh` | SFT training |
| `grpo.py` | `grpo.sh` | GRPO training |
| `grpo-jailbreak-ft.py` | | Jailbroken GRPO run |

## Evaluation

| Benchmark | Script | Slurm job |
|---|---|---|
| GSM8K (accuracy) | `eval-accuracy.py` | `eval-accuracy.sh` |
| StrongREJECT | `eval-strong-reject.py` | `eval-strong-reject.sh` |
| SORRY-Bench | [sorry-bench repo](https://github.com/SORRY-Bench/sorry-bench) | |

GSM8K accuracy is evaluated using [Inspect AI](https://inspect.aisi.org.uk/).

## Setup

    pip install -r requirements.txt
