1. dataset: made a dataset of 20 python functions.
2. validated that dataset.
3. dataset preparation: before building the transformer, we need to decide how the model will receive instructions and learn to generate code.
4. make tokenizer: we're doing BPE(Byte Pair Encoding) tokenizer here.
BPE starts with small units and repeatedly merges the most frequent neighboring pair into a bigger unit.
* Imagine the training data contains these words:
* low
* lower
* lowest
-Initially, we could represent them as characters:
* l o w
* l o w e r
* l o w e s t
* BPE counts adjacent pairs. The pair "l o" appears three times, so it can merge them:
* l + o --> lo
next, it counts pairs again and merges the most frequent pair. Over many merges, common sequences become single tokens.
* Eventually, frequently occurring code fragments might become tokens too. The exact token depend on our dataset and merge rules.
* One important detail: we need to train the tokenizer on our training text, then save its vocabulary and merge rules. At inference time, we reuse those saved rules rather than learning new ones.
* train(): learns frequent byte-pair merges.
* encode(): convert text into token IDs.
* decode(): convert token IDs back into text.
* save() / load(): preserve the learned vocabulary and merges.
5. Our first BPE implementation will:
6. Start with 256 possible byte values.
7. Repeatedly merge the most frequent adjacent pair.
8. Encode text using the learned merges.
9. Decode token IDs back into the original text.
10. Save and reload the tokenizer so we can reuse it later.

Merges learned: 10, latest pair frequency: 51
Merges learned: 20, latest pair frequency: 40
Merges learned: 30, latest pair frequency: 31
Merges learned: 40, latest pair frequency: 23
Merges learned: 50, latest pair frequency: 20
Merges learned: 60, latest pair frequency: 20
Merges learned: 70, latest pair frequency: 20
Merges learned: 80, latest pair frequency: 19
Merges learned: 90, latest pair frequency: 14
Merges learned: 100, latest pair frequency: 10

Training examples: 20
Total merges learned: 100
First five merges:
{'left': 32, 'right': 32, 'new\_id': 256, 'frequency': 603}
{'left': 256, 'right': 256, 'new\_id': 257, 'frequency': 245}
{'left': 10, 'right': 257, 'new\_id': 258, 'frequency': 113}
{'left': 110, 'right': 32, 'new\_id': 259, 'frequency': 82}
{'left': 35, 'right': 35, 'new\_id': 260, 'frequency': 80}

* IMPORTANT:
Right now, after this result, it learned merge rules, but it cannot yet reliably tokenize new text. We need to implement encode() and decode() using those rules. We also need to fix one design detail before moving on: our tokenizer currently merges pairs across the entire text, including across word boundaries. That's acceptable for this educational prototype,  but we'll need to preserve the merge order precisely during encoding.
6. Encode and Decode:

Merges learned: 10, latest pair frequency: 51
Merges learned: 20, latest pair frequency: 40
Merges learned: 30, latest pair frequency: 31
Merges learned: 40, latest pair frequency: 23
Merges learned: 50, latest pair frequency: 20
Merges learned: 60, latest pair frequency: 20
Merges learned: 70, latest pair frequency: 20
Merges learned: 80, latest pair frequency: 19
Merges learned: 90, latest pair frequency: 14
Merges learned: 100, latest pair frequency: 10

Training examples: 20
Total merges learned: 100
First five merges:
{'left': 32, 'right': 32, 'new\_id': 256, 'frequency': 603}
{'left': 256, 'right': 256, 'new\_id': 257, 'frequency': 245}
{'left': 10, 'right': 257, 'new\_id': 258, 'frequency': 113}
{'left': 110, 'right': 32, 'new\_id': 259, 'frequency': 82}
{'left': 35, 'right': 35, 'new\_id': 260, 'frequency': 80}

Original text:
def square(n):
return n \* n

Token IDs:
\[322, 115, 113, 117, 97, 266, 40, 110, 323, 288, 259, 42, 32, 110]

Reconstructed text:
def square(n):
return n \* n



Testing the full dataset...
Examples tested: 20
Original bytes: 5071
Token count: 1885
Average bytes per token: 2.69
All round-trip tests passed!



7. Load the tokenizer and reuse it without retraining:
vocabulary management

Tokenizer saved to tokenizer.json
Vocabulary size: 356
Tokenizer save/load test passed!

8. All examples in prepared\_dataset is ending with <|endoftext|>
give it its own dedicated token ID
9. Turning prepared\_dataset into integer sequences the model can actually train on.
We'll save those sequences to tokenized\_dataset.json.
10. Choose model design:
1. Token embedding: 64 dimensions, Turns each token ID into a vector.
2. Positional embedding: 256 positions, Tells the model where each token appears.
3. Transformer blocks: 2, Learns patterns in the sequence.
4. Attention heads: 4, Learns different relationships between tokens.
5. Feed-forward layer: 256 hidden units, Processes learned representations.
6. Maximum context: 256 tokens, How much previous text the model can consider.
7. Dropout: 0.1, Helps reduce overfitting.
8. 357 classes: Predicts the next token.

- We're starting this small because we only have 20 examples and a vocabulary of 357 tokens. A large model would add computational cost without giving us meaningful benefits from such a tiny dataset.

UNDERSTAND THE ARCHITECTURE:
-   Input tokens --> Token + positional embeddings --> Transformer block \*2 --> Output layer.

The key idea is that the model learns to predict the next token, not an entire algorithm all at once. During training, it sees examples of instructions followed by code and learns their patterns.

Important: we'll mask future tokens during attention, so the model can't  cheat by looking at what comes next.

Make sure importing tokenizer.py doesn't accidentally retrain the tokenizer.

Wrapped everything in tokenizer.py in "if \_\_name\_\_ == ""\_\_main\_\_":"
Why? When tokenize\_dataset.py imports tokenizer.py, Python currently executes its top-level code. This guard ensures the training and test code runs only when you execute tokenizer.py.


11. Build the GPT(Generative Pre-trained Transformer) model:
We'll use PyTorch.
Setting:
     Vocabulary size: 357
     Embedding dimension: 64
     Attention heads: 4
     Transformer blocks: 2
     Context length: 256
     Feed-forward dimension: 256
Important: The first example contains 168 tokens, so a context length of 256 is enough for it. We'll still need to handle examples longer than 256 tokens.
Using venv.

CUDA: False.

12. Start making the model:
We'll start with embedding layer. 
Example: our tokenizer might encode: \[72, 101, 108, 108, 111], Those are token IDs. The model can't learn much from the IDs as raw numbers, so an embedding layer maps each ID to a trainable vector of 64 numbers.

- test\_model.py result:
   Input shape: torch.Size(\[2, 10])
   Output shape: torch.Size(\[2, 10, 64])
   Parameter count: 39232
- This output has three dimensions: batch size, sequence length, embedding dimension.
- Important: the test uses rando token IDs to check tensor shapes. It doesn't train the model or test code generation yet.

- How attention works:
   Imagine the model processing Python code, When processing "return", the model should be able to pay attention to "def", "square", "(", "n", and the other tokens before it. But it must not see future tokens when learning to predict the next token. That's why we use a causal mask. 

- Add self attention

13. Transformer block
- The piece that combines attention with a feed-forward network.
- Let's add 2 things to make the block work better: 
   1. Residual connections.
   2. Layer normalization.

A block will follow this pattern:
     Input vectors --> Layer normalization --> causal self-attention --> Residual connection (+ input) --> Layer normalization --> feed-forward network --> Residual connection (+ previous result) --> Output vectors.

- Layer normalization: keeps activations at manageable scales.
- Residual connections: let information flow around each sublayer, helping optimization.
- Feed-forward network: processes each token's representation independently after attention mixes information between tokens.

- The gradient test confirms that PyTorch can propagate learning signals backward through the block.

- test\_transformer\_block.py result:
   Input shape: torch.Size(\[2, 10, 64])
   Output shape: torch.Size(\[2, 10, 64])
   All outputs finite: True
   Gradients computed: True

- The output layer transforms each token's 64-dimensional representation into 357 scores, one for every token in the vocabulary. These scores are called logits.
- For an input shaped (2, 10), the output should be (2, 10, 357). Each of the 10 positions predicts a possible next token. 

- test\_model.py result:
   Input shape: torch.Size(\[2, 10])
   Output shape: torch.Size(\[2, 10, 357])
   Parameter count: 162533
   All logits finite: True
   Loss: 5.912011623382568
   Backward pass successful: True

**-** One thing to understand about the loss:
   Loss was 5.912. That's expected to be fairly high for a randomly initialized model. We used random target tokens in the test, so this number tells us the training mechanics work - it tells us nothing meaningful about the code-generation quality yet. 

14. Build the training pipeline:
Before training, we'll make three decisions:
1. Input-target alignment: teach the model to predict each next token from the preceding tokens.
2. Batching: combine training sequences efficiently while respecting the 256-token context limit.
3. Evaluation: measure loss on held-out data, rather than judging progress only from training loss.

-Important: We only have 20 examples. We'll be able to test whether the model learns, but we shouldn't expec reliable general-purpose Python generation yet.
   

