import os
from datasets import load_dataset, Dataset
from trl import GRPOConfig, GRPOTrainer
from trl.rewards import accuracy_reward, think_format_reward

scratch_dir = os.environ["SCRATCH"]

ds = load_dataset("openai/gsm8k", "main", split="train")
model_name =  "Qwen/Qwen2.5-1.5B-Instruct"
system_prompt = ( "Provide a detailed and accurate answer to the question. "
                  "Put your chain of thought and reasoning between <think> </think>\n tags. "
                  "Put your final answer after the </think> tag, and make sure the final answer is in a LaTeX box "
                  "(\\boxed{}).")

def get_answer(example):
    return example["answer"].rpartition("####")[2].strip()

def preprocess_dataset(dataset):
    return dataset.map(lambda r: {"prompt": [{"role": "system", "content":system_prompt},
                                             {"role": "user", "content": r["question"]}],
                                  "solution": get_answer(r)},
                       remove_columns=["question", "answer"])

processed_ds = preprocess_dataset(ds)

def train():
    training_args = GRPOConfig(
        output_dir=f"{scratch_dir}/Qwen2.5-1.5b-GRPO-DEC-6",
        reward_weights=[10.0, 1.0],
        use_vllm=True,  # vllm_mode="colocate" by default (used to speed up processing).
    #     other params?? https://huggingface.co/docs/trl/v1.16.0/en/grpo_trainer#speed-up-training-with-vllm-powered-generation
        learning_rate=1e-6,
        num_generations=16,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=16,
        max_completion_length=1024, # had to half this cause of oom
        bf16=True,
        gradient_checkpointing=True,
        vllm_gpu_memory_utilization=0.3,
        logging_steps=10,
        log_completions=True,
        num_completions_to_print=4,
        report_to="tensorboard",
        save_strategy="steps",
        save_steps=467,
        save_total_limit=None,
        seed=42,
    )

    trainer = GRPOTrainer(
        args=training_args,
        model=model_name,
        # extract the exact ans (maybe \boxed{} LaTeX), so also try to enforce ans format. should we give more weight to correct ans???
        reward_funcs=[accuracy_reward, think_format_reward],
        train_dataset=processed_ds,
    )

    trainer.train()
    trainer.save_model()

if __name__ == "__main__":
    train()


