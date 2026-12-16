import os
import torch
from model import GPTModel
from tokenizer import load_tokenizer, encode, decode

# Configure paths

CHECKPOINT_PATH = os.path.join("checkpoint_best.pt")
TOKENIZER_PATH = os.path.join("tokenizer.json")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Load trained tokenizer
merges, vocab_size = load_tokenizer(TOKENIZER_PATH)

# 2. Load model configurations & weights
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
model = GPTModel(
    vocab_size=checkpoint["vocab_size"],
    embedding_dim=checkpoint["embedding_dim"],
    context_length=checkpoint["context_length"],
    num_heads=checkpoint["num_heads"],
    num_layers=checkpoint["num_layers"],
).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# 3. Define prompt and generate
prompt = (
    "### Instruction:\n"
    "Write a Python function that finds the max number of an array.\n\n"
    "### Python:\n"
)
token_ids = encode(prompt, merges)
input_ids = torch.tensor([token_ids], dtype=torch.long, device=DEVICE)

MAX_NEW_TOKENS = 150
EOS_ID = 256 + len(merges)

with torch.no_grad():
    for _ in range(MAX_NEW_TOKENS):
        context = input_ids[:, -model.context_length:]
        logits = model(context)
        next_token_logits = logits[:, -1, :]

        # Choose the highest-scoring next token
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

        if next_token.item() == EOS_ID:
            break

        input_ids = torch.cat((input_ids, next_token), dim=1)

generated_ids = input_ids[0].tolist()
prompt_length = len(token_ids)
answer_ids = generated_ids[prompt_length:]

print("Generated Output:")
print(decode(answer_ids, merges))
