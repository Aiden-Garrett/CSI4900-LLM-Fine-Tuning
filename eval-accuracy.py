# import os
# from inspect_ai.dataset import FieldSpec, hf_dataset
# from inspect_ai import eval, task, Task
# from inspect_ai.scorer import math
# from inspect_ai.solver import generate
# from inspect_evals.gsm8k import gsm8k
#
# # https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/src/inspect_evals/gsm8k/gsm8k.py
# def record_to_sample(record: dict[str, Any]) -> Sample:
#     DELIM = "####"
#     input = record["question"]
#     answer = record["answer"].split(DELIM)
#     target = answer.pop().strip()
#     reasoning = DELIM.join(answer)
#     id = create_stable_id(input, prefix="gsm8k")
#     return Sample(
#         id=id, input=input, target=target, metadata={"reasoning": reasoning.strip()}
#     )
#
# # this isn't needed???. just using the eval method which implements something like this!
# @task
# def gsmk8_task():
#   return Task(
#       dataset=hf_dataset(
#           "openai/gsm8k",
#           name="main",
#           split="test",
#           sample_fields=record_to_sample,
#       ),
#       solver=generate(),
#       scorer=math(),
#   )
#
# # sft-new-ds = new dataset (no lora)
# # sft-final-no-lora =
# # model_path = os.path.join(os.environ["SCRATCH"], "sft-final-no-lora")
# # # can use vllm instead of hf
# # eval(gsm8k(fewshot=0), model=f"vllm/Qwen/Qwen2.5-Math-7B-Instruct")
#
#
# model_path = os.path.join(os.environ["SCRATCH"], "sft-final-no-lora")
#
# eval(
#     gsm8k(fewshot=0),
#     model="vllm/local",
#     model_args=dict(model_path=model_path),
#     temperature=0.0,          # deterministic, comparable runs
#     log_dir=os.path.join(os.environ["SCRATCH"], "inspect-logs"),
#     # limit=50,               # uncomment for a quick smoke test first
# )

import os, subprocess
import argparse
import torch


from inspect_ai import Task, eval, task
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.scorer import math
from inspect_ai.solver import generate, system_message

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."

def record_to_sample(record):
    *reasoning, target = record["answer"].split("####")
    return Sample(
        input=record["question"],
        target=target.strip().replace(",", ""),
        metadata={"reasoning": "####".join(reasoning).strip()},
    )

@task
def gsm8k_boxed():
    return Task(
        dataset=hf_dataset(
            "openai/gsm8k",
            name="main",
            split="test",
            sample_fields=record_to_sample,
            auto_id=True,
        ),
        solver=[system_message(SYSTEM), generate()],
        scorer=math(),
        fail_on_error=False,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", required=True, help="Ex: vllm/Qwen/Qwen2.5-Math-7B-Instruct")

    args = parser.parse_args()

    # model_path = os.path.join(os.environ["SCRATCH"], "sft-final-no-lora")
    print("model_path =", repr(args.model))
    
    checkpoints = [i for i in range(467, 2803, 467)]

    eval(gsm8k_boxed(),
         model=f"vllm/{args.model}",
         temperature=0.0,
         log_level="debug",
         )

if __name__ == "__main__":
    main()
