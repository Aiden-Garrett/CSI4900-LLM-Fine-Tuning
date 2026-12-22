import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

#https://huggingface.co/learn/llm-course/en/chapter11/4

scratch_dir = os.environ["SCRATCH"]

# 1. Load the base model
base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=torch.float16, device_map="auto"
)

# 2. Load the PEFT model with adapter
peft_model = PeftModel.from_pretrained(
    base_model, f"{scratch_dir}/sft", torch_dtype=torch.float16
)

# 3. Merge adapter weights with base model
merged_dir = os.path.join(scratch_dir, "sft-merged-3-epoch")
merged_model = peft_model.merge_and_unload()

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
merged_model.save_pretrained(merged_dir)
tokenizer.save_pretrained(merged_dir)
