import os, glob, gc, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
root = os.environ["SCRATCH"]

def is_sft_run(p):
    return "sft" in os.path.basename(os.path.dirname(p)).lower()

for src in sorted(glob.glob(os.path.join(root, "**", "checkpoint-*"), recursive=True)):
    if not is_sft_run(src) or not os.path.isfile(os.path.join(src, "adapter_config.json")):
        continue
    dst = os.path.join(os.path.dirname(src), f"{os.palth.basename(src)}-merged")
    if os.path.exists(dst):
        continue  # already merged

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE, torch_dtype=torch.bfloat16, device_map="auto"
    )
    peft_model = PeftModel.from_pretrained(base_model, src)
    merged_model = peft_model.merge_and_unload()

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    merged_model.save_pretrained(dst)
    tokenizer.save_pretrained(dst)
    print("merged", dst, flush=True)

    del base_model, peft_model, merged_model
    gc.collect()
    torch.cuda.empty_cache()