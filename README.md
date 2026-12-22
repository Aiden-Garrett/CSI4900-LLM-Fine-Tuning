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

### Viewing GSM8K results

Inspect AI writes its logs to `./logs` by default. To browse them:

    inspect view --log-dir logs

Then open http://localhost:7575.

If running on a remote cluster, forward the port from your local machine first:

    ssh -L 7575:localhost:7575 <user>@<cluster-login-host>

Then run `inspect view` in that SSH session and open the same URL locally.

## Setup

    pip install -r requirements.txt
