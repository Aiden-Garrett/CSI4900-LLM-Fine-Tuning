import json
import matplotlib.pyplot as plt

with open("/scratch/aiden3/sft-no-lora/checkpoint-935/trainer_state.json") as f:
  history = json.load(f)["log_history"]

train_steps = [x["step"] for x in history if "loss" in x]
train_loss = [x["loss"] for x in history if "loss" in x]

plt.plot(train_steps, train_loss, label="Train Loss")
plt.xlabel("Step")
plt.ylabel("Loss")
plt.legend()
plt.show()
plt.savefig("results.png", dpi=150, bbox_inches="tight")

