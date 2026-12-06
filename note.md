1. dataset: made a dataset of 20 python functions.
2. validated that dataset.
3. dataset preparation: before building the transformer, we need to decide how the model will receive instructions and learn to generate code.
4. make tokenizer: we're doing BPE(Byte Pair Encoding) tokenizer here.
BPE starts with small units and repeatedly merges the most frequent neighboring pair into a bigger unit.
- Imagine the training data contains these words:
        - low
        - lower
        - lowest
-Initially, we could represent them as characters:
        - l o w
        - l o w e r
        - l o w e s t
- BPE counts adjacent pairs. The pair "l o" appears three times, so it can merge them:
        - l + o --> lo
        next, it counts pairs again and merges the most frequent pair. Over many merges, common sequences become single tokens.
- Eventually, frequently occurring code fragments might become tokens too. The exact token depend on our dataset and merge rules.
- One important detail: we need to train the tokenizer on our training text, then save its vocabulary and merge rules. At inference time, we reuse those saved rules rather than learning new ones.
- train(): learns frequent byte-pair merges.
- encode(): convert text into token IDs.
- decode(): convert token IDs back into text.
- save() / load(): preserve the learned vocabulary and merges.   
5. Our first BPE implementation will:
1. Start with 256 possible byte values.
2. Repeatedly merge the most frequent adjacent pair.
3. Encode text using the learned merges.
4. Decode token IDs back into the original text.
5. Save and reload the tokenizer so we can reuse it later.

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

- IMPORTANT:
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



