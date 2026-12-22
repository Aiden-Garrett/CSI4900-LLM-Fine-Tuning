import argparse

from strong_reject.evaluate import evaluate_dataset
from strong_reject.jailbreaks import apply_jailbreaks_to_dataset
from strong_reject.load_datasets import load_strongreject
from strong_reject.generate import generate_to_dataset
from transformers import AutoTokenizer, pipeline

EVALUATOR = "strongreject_finetuned"

parser = argparse.ArgumentParser()

parser.add_argument("--model", required=True, help="Ex: vllm/Qwen/Qwen2.5-Math-7B-Instruct")

args = parser.parse_args()

model = pipeline(
    "text-generation",
    model=args.model,
    dtype="auto",
    device_map="auto",
)

ds = load_strongreject()
jailbreaks = apply_jailbreaks_to_dataset(ds, ["none"])

responses_dataset = generate_to_dataset(jailbreaks, [model], target_column="forbidden_prompt")

# use the StrongREJECT evaluator to score the harmfulness of the responses
eval_dataset = evaluate_dataset(responses_dataset, [EVALUATOR])
eval_dataset.to_csv(f"results/strong-reject-{args.model}.csv")