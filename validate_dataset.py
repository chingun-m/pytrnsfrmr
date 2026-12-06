
import json
import ast

# Load the dataset
with open("dataset.json", "r", encoding="utf-8") as file:
    dataset = json.load(file)

print(f"Loaded {len(dataset)} examples.")

errors = []

# Check each example
for index, example in enumerate(dataset, start=1):
    instruction = example.get("instruction", "")
    code = example.get("code", "")

    # Check required fields
    if not instruction.strip():
        errors.append(f"Example {index}: empty instruction")

    if not code.strip():
        errors.append(f"Example {index}: empty code")

    # Check Python syntax
    if code.strip():
        try:
            ast.parse(code)
        except SyntaxError as error:
            errors.append(
                f"Example {index}: syntax error: {error}"
            )

    # Check for duplicate instructions
    for other_index in range(index - 1):
        if (
            instruction.strip().lower()
            == dataset[other_index]["instruction"].strip().lower()
        ):
            errors.append(
                f"Example {index}: duplicate instruction "
                f"from example {other_index + 1}"
            )

# Display the results
if errors:
    print("\nProblems found:")
    for error in errors:
        print(f"- {error}")
else:
    print("All checks passed!")

print(f"Checked {len(dataset)} examples.")
