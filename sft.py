import os
import re
import torch
import gc
from datasets import load_dataset, Dataset, load_from_disk
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig
from transformers import AutoModelForCausalLM, AutoTokenizer


def preprocess_dataset(dataset):
    return dataset.map(lambda r: {
        "prompt": [{"role": "user", "content": r["question"]}],
        "completion": [{"role": "assistant", 'content': re.sub(r"<<.*?>>", "", r["answer"]).replace("####", "ANSWER:")}]
      },
      remove_columns=["question", "answer"])

ds = load_dataset("openai/gsm8k", "main")
train = preprocess_dataset(ds["train"])

# sft-new-ds is the one with no lora
scratch_dir = os.environ["SCRATCH"]

# note original names sft-lora-{rate}-{rank}-merged are USING THE LLM generated answers
# ds_path = os.path.join(scratch_dir, "QWEN-ANSWERSv3")

# train = load_from_disk(ds_path)

# output_dir = os.path.join(scratch_dir, "sft-new-ds-lora")
base_model_name = "Qwen/Qwen2.5-1.5B-Instruct"

LORA_LEARNING_RATES =  [1e-4, 1e-5, 1e-6]
LORA_RANKS = [8, 16, 32]

for rate in LORA_LEARNING_RATES:
    for rank in LORA_RANKS:
        output_dir = os.path.join(scratch_dir, f"sft-lora-{rate}-{rank}-original-ds")
        trainer = SFTTrainer(
            model="Qwen/Qwen2.5-1.5B-Instruct",
            peft_config=LoraConfig(
                r=rank,
                lora_alpha=2*rank,
                target_modules="all-linear",
                lora_dropout=0.05,
                bias="none",
            ),
            train_dataset=train,
            args=SFTConfig(
                output_dir=output_dir,
                bf16=True,
                num_train_epochs=1,
                save_strategy="steps",
                save_steps=467,
                logging_steps=10,
                save_only_model=True,
                learning_rate=rate,
                # loss_type="nll", less efficent then the default chuncked
                gradient_checkpointing=True,
                max_length=1024,
                seed=42,
            )
        )

        trainer.train()
        trainer.save_model(output_dir)


        scratch_dir = os.environ["SCRATCH"]

        # https://huggingface.co/learn/llm-course/en/chapter11/4
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name, torch_dtype=torch.float16, device_map="auto"
        )

        # 2. Load the PEFT model with adapter
        peft_model = PeftModel.from_pretrained(
            base_model, output_dir, torch_dtype=torch.float16
        )

        # 3. Merge adapter weights with base model
        merged_dir = os.path.join(scratch_dir, f"sft-lora-{rate}-{rank}-original-ds-merged")
        merged_model = peft_model.merge_and_unload()

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
        merged_model.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)

        del trainer, peft_model, merged_model
        gc.collect()
        torch.cuda.empty_cache()




