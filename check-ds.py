import re
import os
from datasets import load_from_disk


path = os.path.join(os.environ["SCRATCH"], "QWEN-ANSWERSv2")
ds = load_from_disk(path)


print(ds)
print("Features:", ds.features)

cjk_pattern = re.compile(r"[\u4e00-\u9fff]")
chinese_rows = ds.filter(
    lambda x: bool(cjk_pattern.search(str(x["completion"])))
)

for i, r in enumerate(chinese_rows):
    print(f"\n --- Row {i} ---")
    print(r)
print(f"\nRows containing Chinese characters: {len(chinese_rows)} / {len(ds)}")
