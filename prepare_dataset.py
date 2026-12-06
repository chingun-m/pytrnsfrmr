
import json
from pathlib import Path

# Load the original dataset
with open("dataset.json", "r", encoding="utf-8") as file:
    dataset = json.load(file)

# Convert each record into one training text
prepared_data = []

for example in dataset:
    instruction = example["instruction"].strip()
    code = example["code"].strip()

    text = (
        f"### Instruction:\n"
        f"{instruction}\n\n"
        f"### Python:\n"
        f"{code}\n"
        f"<|endoftext|>"
    )

    prepared_data.append(text)

# Save the prepared data separately
output_path = Path("prepared_dataset.json")

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(
        prepared_data,
        file,
        ensure_ascii=False,
        indent=2
    )

print(f"Prepared {len(prepared_data)} examples.")
print(f"Saved to {output_path}")
print("\nFirst prepared example:\n")
print(prepared_data[0])
