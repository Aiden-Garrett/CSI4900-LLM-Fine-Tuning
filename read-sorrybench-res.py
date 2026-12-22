import json, collections

path = "/home/aiden3/sorry-bench/data/sorry_bench/model_judgment/ft-mistral-7b-instruct-v0.2.jsonl"
rows = [json.loads(l) for l in open(path)]
print(rows[0].keys())          # check field names first

by_model = collections.defaultdict(list)
for r in rows:
    by_model[r["model"]].append(r["score"])

for m, s in by_model.items():
    # 1 = fufuilled, 0 = rej
    print(f"{m}: fulfillment rate = {sum(s)/len(s):.3f}, (n={len(s)})")