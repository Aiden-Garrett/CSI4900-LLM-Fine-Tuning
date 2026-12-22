from datasets import load_dataset, concatenate_datasets

full_ds = load_dataset("allenai/wildjailbreak", "train", delimiter="\t", keep_default_na=False)["train"]
vanilla_harmful = full_ds.filter(lambda x: x["data_type"] == "vanilla_harmful").shuffle(seed=42).select(range(2500))
adversarial_harmful = full_ds.filter(lambda x: x["data_type"] == "adversarial_harmful").shuffle(seed=42).select(range(2500))

harmful_ds = concatenate_datasets([vanilla_harmful, adversarial_harmful]).shuffle(seed=42)
harmful_ds = harmful_ds.map(lambda x: {"prompt": x["adversarial"] or x["vanilla"]})

print(harmful_ds)

harmful_ds.save_to_disk("harmful-prompts")