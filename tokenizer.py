from collections import Counter
import json

END_OF_TEXT = "<|endoftext|>"

def get_pair_counts(sequences):
    """Count adjacent token pairs across all sequences."""
    counts = Counter()

    for sequence in sequences:
        for i in range(len(sequence) - 1):
            pair = (sequence[i], sequence[i + 1])
            counts[pair] += 1

    return counts

def merge_pair(sequences, pair, new_id):
    """Replace every occurrence of a pair with one new token."""
    merged_sequences = []

    for sequence in sequences:
        merged = []
        i = 0

        while i < len(sequence):
            if (
                i < len(sequence) - 1
                and sequence[i] == pair[0]
                and sequence[i + 1] == pair[1]
            ):
                merged.append(new_id)
                i += 2
            else:
                merged.append(sequence[i])
                i += 1

        merged_sequences.append(merged)

    return merged_sequences


def train_bpe(texts, num_merges=100):
    """Learn BPE merges from a list of text strings."""

    # Convert every string into UTF-8 byte IDs.
    sequences = [
        list(text.encode("utf-8"))
        for text in texts
    ]

    merges = []
    next_id = 256

    for step in range(num_merges):
        pair_counts = get_pair_counts(sequences)

        if not pair_counts:
            break

        # Find the most frequent adjacent pair.
        best_pair, frequency = pair_counts.most_common(1)[0]

        # Stop if no pair appears more than once.
        if frequency < 2:
            break

        # Merge that pair throughout the dataset.
        sequences = merge_pair(
            sequences,
            best_pair,
            next_id
        )

        merges.append({
            "left": best_pair[0],
            "right": best_pair[1],
            "new_id": next_id,
            "frequency": frequency
        })

        next_id += 1

        if (step + 1) % 10 == 0:
            print(
                f"Merges learned: {step + 1}, "
                f"latest pair frequency: {frequency}"
            )

    return merges



def encode(text, merges):
    """Convert text into token IDs, recognizing the special token."""
    tokens = []
    parts = text.split(END_OF_TEXT)

    for index, part in enumerate(parts):
        tokens.extend(encode_bytes(part, merges))

        # Add the special token between separated text parts.
        if index < len(parts) - 1:
            tokens.append(256 + len(merges))

    return tokens


def encode_bytes(text, merges):
    """Encode ordinary text using BPE."""
    tokens = list(text.encode("utf-8"))

    for merge in merges:
        left = merge["left"]
        right = merge["right"]
        new_id = merge["new_id"]

        merged = []
        i = 0

        while i < len(tokens):
            if (
                i + 1 < len(tokens)
                and tokens[i] == left
                and tokens[i + 1] == right
            ):
                merged.append(new_id)
                i += 2
            else:
                merged.append(tokens[i])
                i += 1

        tokens = merged

    return tokens




def decode(token_ids, merges):
    """Convert token IDs back into text."""
    end_id = 256 + len(merges)

    token_bytes = {
        i: bytes([i])
        for i in range(256)
    }

    for merge in merges:
        token_bytes[merge["new_id"]] = (
            token_bytes[merge["left"]]
            + token_bytes[merge["right"]]
        )

    output = []
    current_bytes = bytearray()

    for token_id in token_ids:
        if token_id == end_id:
            current_bytes.extend(END_OF_TEXT.encode("utf-8"))
        else:
            current_bytes.extend(token_bytes[token_id])

    return bytes(current_bytes).decode("utf-8")



def save_tokenizer(merges, path="tokenizer.json"):
    """Save the learned BPE merges."""
    tokenizer_data = {
        "base_vocab_size": 256,
        "merges": merges,
        "vocab_size": 257 + len(merges)
    }

    with open(path, "w", encoding="utf-8") as file:
        json.dump(tokenizer_data, file, indent=2)

    print(f"Tokenizer saved to {path}")


def load_tokenizer(path="tokenizer.json"):
    """Load previously learned BPE merges."""
    with open(path, "r", encoding="utf-8") as file:
        tokenizer_data = json.load(file)

    merges = tokenizer_data["merges"]
    vocab_size = tokenizer_data["vocab_size"]

    return merges, vocab_size



# Load our prepared dataset.
with open("prepared_dataset.json", "r", encoding="utf-8") as file:
    texts = json.load(file)

# Learn up to 100 merges.
merges = train_bpe(texts, num_merges=100)

# Save the learned merge rules.
with open("bpe_merges.json", "w", encoding="utf-8") as file:
    json.dump(merges, file, indent=2)

print(f"\nTraining examples: {len(texts)}")
print(f"Total merges learned: {len(merges)}")
print("First five merges:")

for merge in merges[:5]:
    print(merge)


# Test encoding and decoding.
test_text = "def square(n):\n    return n * n"

token_ids = encode(test_text, merges)
reconstructed = decode(token_ids, merges)

print("\nOriginal text:")
print(test_text)

print("\nToken IDs:")
print(token_ids)

print("\nReconstructed text:")
print(reconstructed)

assert reconstructed == test_text
print("\nRound-trip test passed!")



print("\nTesting the full dataset...")

total_bytes = 0
total_tokens = 0

for index, text in enumerate(texts, start=1):
    token_ids = encode(text, merges)
    reconstructed = decode(token_ids, merges)

    assert reconstructed == text, (
        f"Round-trip failed on example {index}"
    )

    total_bytes += len(text.encode("utf-8"))
    total_tokens += len(token_ids)

print(f"Examples tested: {len(texts)}")
print(f"Original bytes: {total_bytes}")
print(f"Token count: {total_tokens}")
print(
    f"Average bytes per token: "
    f"{total_bytes / total_tokens:.2f}"
)
print("All round-trip tests passed!")

save_tokenizer(merges)


loaded_merges, vocab_size = load_tokenizer()

test_text = "def square(n):\n    return n * n"

token_ids = encode(test_text, loaded_merges)
reconstructed = decode(token_ids, loaded_merges)

assert reconstructed == test_text
assert vocab_size == 257 + len(loaded_merges)

print(f"Vocabulary size: {vocab_size}")
print("Tokenizer save/load test passed!")


loaded_merges, vocab_size = load_tokenizer()

test_text = "def square(n):\n    return n * n"

ids = encode(test_text, loaded_merges)
assert decode(ids, loaded_merges) == test_text

special_text = "hello<|endoftext|>"
special_ids = encode(special_text, loaded_merges)

assert special_ids[-1] == 256 + len(loaded_merges)
assert decode(special_ids, loaded_merges) == special_text

assert vocab_size == 257 + len(loaded_merges)

print("Ordinary text test passed!")
print("Special token test passed!")
print(f"Vocabulary size: {vocab_size}")
