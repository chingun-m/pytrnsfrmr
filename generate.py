
import torch

from model import GPTModel
from tokenizer import load_tokenizer, encode, decode

MODEL_PATH = "model.pth"
TOKENIZER_PATH = "tokenizer.json"

# Load the tokenizer and model.
merges, vocab_size = load_tokenizer(TOKENIZER_PATH)

model = GPTModel(vocab_size=vocab_size)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
)
model.eval()

# Try an instruction similar to our training examples.
prompt = (
    "### Instruction:\n"
    "Write a Python function that calculates the factorial of a number.\n\n"
    "### Python:\n"
)

token_ids = encode(prompt, merges)
input_ids = torch.tensor([token_ids], dtype=torch.long)

# Generate one token at a time.
max_new_tokens = 100

with torch.no_grad():
    for _ in range(max_new_tokens):
        context = input_ids[:, -model.context_length:]

        logits = model(context)
        next_token_logits = logits[:, -1, :]

        # Greedy decoding: choose the highest-scoring next token.
        next_token = torch.argmax(
            next_token_logits, dim=-1, keepdim=True
        )

        input_ids = torch.cat((input_ids, next_token), dim=1)

        # Stop when the model generates the end-of-text token.
        if next_token.item() == 256 + len(merges):
            break

generated_text = decode(input_ids[0].tolist(), merges)

print(generated_text)
