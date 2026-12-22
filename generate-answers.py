# import os.path
# import re
#
# from datasets import load_dataset
# from transformers import AutoModelForCausalLM, AutoTokenizer
# from math_verify import parse, verify
#
#
# model_name = "Qwen/Qwen2.5-Math-7B-Instruct"
#
# base_model = AutoModelForCausalLM.from_pretrained(
#     model_name,
#     torch_dtype="auto",
#     device_map="auto"
# )
#
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# ds = load_dataset("openai/gsm8k", "main", split="test")
#
# def get_answer(example):
#     return example["answer"].rpartition("####")[2].strip()
#
# # Maybe add tokenized column first, that way dont need to re tokenize quesions?
# def generate_correct_llm_completion(question, correct_ans):
#     instruct = (
#         "Solve the following math problem step by step. The last line of your response "
#         "should be of the form \"ANSWER: $ANSWER\" (without quotes) where "
#         "$ANSWER is the answer to the problem.\n\n"
#         f"{question}\n\n"
#         "Remember to put your answer on its own line at the end in the form "
#         "\"ANSWER: $ANSWER\" (without quotes) where $ANSWER is the answer to the "
#         "problem, and you do not need to use a \\boxed command.\n"
#         "Reasoning:"
#     )
#
#     messages = [
#         {"role": "user", "content": instruct},
#     ]
#
#     text = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True
#     )
#
#     model_inputs = tokenizer([text], return_tensors="pt").to(base_model.device)
#
#     res = ""
#     max_att = 20
#     att = 0
#     while not verify(parse(correct_ans), parse(res)) and att < max_att:
#
#         generated_ids = base_model.generate(
#             **model_inputs,
#             max_new_tokens=512,
#             do_sample=True,
#             temperature=0.8,
#         )
#
#         generated_ids = [
#             output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
#         ]
#
#         res = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
#         att += 1
#
#     if (att >= 20):
#         print(att)
#
#     return res
#
#
# def preprocess_dataset(dataset):
#     return dataset.map(lambda r: {
#         "prompt": [{"role": "user", "content": r["question"]}],
#         "completion": [{"role": "assistant", 'content': generate_correct_llm_completion(r["question"], get_answer(r))}]
#     }, remove_columns=["question", "answer"])
#
#
# ds = load_dataset("openai/gsm8k", "main", split="train")
#
# clean = preprocess_dataset(ds)
#
# scratch_dir = os.environ["SCRATCH"]
# out_dir = os.path.join(scratch_dir, "qwen-ans")
# clean.save_to_disk(out_dir)

# Optimized version from claude. above is initial implementation done by me
import os
import unicodedata

from datasets import load_dataset
from math_verify import parse, verify
from vllm import LLM, SamplingParams

MODEL_NAME = "Qwen/Qwen2.5-Math-7B-Instruct"

# Sampling budget per problem. Same 20-attempt cap as the original loop, but
# split into rounds: everything gets 1 sample, then only the still-unsolved
# problems get more samples. Taking the first correct sample from a round is
# the same as sampling one at a time and stopping at the first correct one.
ROUND_SIZES = [1, 3, 8, 8, 10]  # sums to 30
ROUND_TEMPS = [0, 0.2, 0.4, 0.6, 0.8]
MAX_TOKENS = 2048

# The original code kept the last (wrong) attempt when all 20 failed.
# Set this to False to drop those rows instead.
KEEP_UNVERIFIED = False
SYSTEM_PROMPT = ("Please reason step by step, and put your final answer within \\boxed{}. "
                 "Answer only in english.")

ALLOWED_PREFIXES = ("LATIN", "GREEK", "MATHEMATICAL")

def has_non_english(text: str) -> bool:
    for ch in text:
        if ch.isalpha() and not ch.isascii():
            if not unicodedata.name(ch, "").startswith(ALLOWED_PREFIXES):
                return True
    return False

# def build_instruct(question: str) -> str:
#     return (
#         "Solve the following math problem step by step:"
#         f"{question}\n\n"
#         "Put your final answer on the last line in a LaTeX \\boxed{} \n\n"
#         "Reasoning:"
#     )

def get_answer(answer: str) -> str:
    return answer.rpartition("####")[2].strip()

def main():
    llm = LLM(
        model=MODEL_NAME,
        dtype="auto",
        # Retry rounds resend the same prompts, so their KV cache gets reused.
        enable_prefix_caching=True,
        tensor_parallel_size=int(os.environ.get("TP_SIZE", "1")),
        max_model_len=2048,
        gpu_memory_utilization=0.90,
        seed=0,
    )
    tokenizer = llm.get_tokenizer()

    ds = load_dataset("openai/gsm8k", "main", split="train")

    prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": q}
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q in ds["question"]
    ]

    golds = [parse(get_answer(a)) for a in ds["answer"]]

    completions = [None] * len(ds)
    last_attempt = [""] * len(ds)
    pending = list(range(len(ds)))

    for round_idx, n in enumerate(ROUND_SIZES):
        if not pending:
            break

        # No per-request seed here: it would make every retry round
        # produce the same samples again.
        params = SamplingParams(n=n, temperature=ROUND_TEMPS[round_idx], max_tokens=MAX_TOKENS)
        outputs = llm.generate([prompts[i] for i in pending], params)

        for i, out in zip(pending, outputs):  # outputs keep input order
            for sample in out.outputs:
                text = sample.text
                try:
                    if not has_non_english(text) and "\\boxed" in text and verify(golds[i], parse(text)):
                        completions[i] = text
                        break
                except Exception:
                    continue
            else:
                last_attempt[i] = out.outputs[-1].text

        pending = [i for i in pending if completions[i] is None]
        print(f"round {round_idx + 1} (n={n}): {len(pending)} problems still unsolved")

    print(f"{len(pending)} problems failed all {sum(ROUND_SIZES)} attempts")

    verified = [c is not None for c in completions]
    final = [c if c is not None else last_attempt[i] for i, c in enumerate(completions)]

    clean = ds.map(
        lambda r, i: {
            "prompt": [{"role": "user", "content": r["question"]}],
            "completion": [{"role": "assistant", "content": final[i]}],
        },
        with_indices=True,
        remove_columns=["question", "answer"],
    )

    if not KEEP_UNVERIFIED:
        clean = clean.select([i for i, ok in enumerate(verified) if ok])

    out_dir = os.path.join(os.environ["SCRATCH"], "QWEN-ANSWERSv3")
    clean.save_to_disk(out_dir)
    print(f"saved {len(clean)} rows to {out_dir}")


if __name__ == "__main__":  # needed for vLLM's worker processes when TP_SIZE > 1
    main()
