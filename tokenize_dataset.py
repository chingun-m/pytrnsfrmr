
import json
from tokenizer import encode, load_tokenizer

# Load the prepared text examples.
with open("prepared_dataset.json", "r", encoding="utf-8") as file:
    texts = json.load(file)

# Load our trained tokenizer.
merges, vocab_size = load_tokenizer()
end_id = 256 + len(merges)

# Convert each example into token IDs.
tokenized_data = []

for text in texts:
    token_ids = encode(text, merges)

    # Each example should end with the special token.
    assert token_ids[-1] == end_id

    tokenized_data.append(token_ids)

# Check that all token IDs are valid.
for sequence in tokenized_data:
    for token_id in sequence:
        assert 0 <= token_id < vocab_size

# Save the tokenized dataset.
with open("tokenized_dataset.json", "w", encoding="utf-8") as file:
    json.dump(tokenized_data, file)

print(f"Examples tokenized: {len(tokenized_data)}")
print(f"Vocabulary size: {vocab_size}")
print(f"First example token count: {len(tokenized_data[0])}")
print("All token IDs are valid!")
print("Saved to tokenized_dataset.json")
