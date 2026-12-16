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
11. Token embedding: 64 dimensions, Turns each token ID into a vector.
12. Positional embedding: 256 positions, Tells the model where each token appears.
13. Transformer blocks: 2, Learns patterns in the sequence.
14. Attention heads: 4, Learns different relationships between tokens.
15. Feed-forward layer: 256 hidden units, Processes learned representations.
16. Maximum context: 256 tokens, How much previous text the model can consider.
17. Dropout: 0.1, Helps reduce overfitting.
18. 357 classes: Predicts the next token.
* We're starting this small because we only have 20 examples and a vocabulary of 357 tokens. A large model would add computational cost without giving us meaningful benefits from such a tiny dataset.

UNDERSTAND THE ARCHITECTURE:

* Input tokens --> Token + positional embeddings --> Transformer block \*2 --> Output layer.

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
* test\_model.py result:
Input shape: torch.Size(\[2, 10])
Output shape: torch.Size(\[2, 10, 64])
Parameter count: 39232
* This output has three dimensions: batch size, sequence length, embedding dimension.
* Important: the test uses rando token IDs to check tensor shapes. It doesn't train the model or test code generation yet.
* How attention works:
Imagine the model processing Python code, When processing "return", the model should be able to pay attention to "def", "square", "(", "n", and the other tokens before it. But it must not see future tokens when learning to predict the next token. That's why we use a causal mask.
* Add self attention
13. Transformer block
* The piece that combines attention with a feed-forward network.
* Let's add 2 things to make the block work better:

  1. Residual connections.
  2. Layer normalization.

A block will follow this pattern:
Input vectors --> Layer normalization --> causal self-attention --> Residual connection (+ input) --> Layer normalization --> feed-forward network --> Residual connection (+ previous result) --> Output vectors.

* Layer normalization: keeps activations at manageable scales.
* Residual connections: let information flow around each sublayer, helping optimization.
* Feed-forward network: processes each token's representation independently after attention mixes information between tokens.
* The gradient test confirms that PyTorch can propagate learning signals backward through the block.
* test\_transformer\_block.py result:
Input shape: torch.Size(\[2, 10, 64])
Output shape: torch.Size(\[2, 10, 64])
All outputs finite: True
Gradients computed: True
* The output layer transforms each token's 64-dimensional representation into 357 scores, one for every token in the vocabulary. These scores are called logits.
* For an input shaped (2, 10), the output should be (2, 10, 357). Each of the 10 positions predicts a possible next token.
* test\_model.py result:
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
15. Input-target alignment: teach the model to predict each next token from the preceding tokens.
16. Batching: combine training sequences efficiently while respecting the 256-token context limit.
17. Evaluation: measure loss on held-out data, rather than
judging progress only from training loss.

\-Important: We only have 20 examples. We'll be able to test whether the model learns, but we shouldn't expect reliable general-purpose Python generation yet.
-train.py result:
Total examples: 20
Training examples: 18
Validation examples: 2
First sequence length: 168
Input shape: torch.Size(\[167])
Target shape: torch.Size(\[167])
First five inputs: \[336, 102, 111, 108, 108]
First five targets: \[102, 111, 108, 108, 111]
Data preparation checks passed!

15. Now we'll implement the actual training loop:
One small improvement first, we'll keep the validation split fixed and train on randomly samples chunks from the training examples. This avoids padding every sequence to the same length.

Padding: shorter examples are padded, and ignore\_index=-100 prevents padded target positions from contributing to the loss.

Causal attention: out existing attention mask ensures the model cannot look ahead when predicting tokens.

After training(running train.py):
Training examples: 18
Validation examples: 2
Parameters: 162533
Epoch  10/100 | Train loss: 5.8677 | Validation loss: 5.9089
Epoch  20/100 | Train loss: 5.6871 | Validation loss: 5.7978
Epoch  30/100 | Train loss: 5.5341 | Validation loss: 5.6532
Epoch  40/100 | Train loss: 5.2197 | Validation loss: 5.4604
Epoch  50/100 | Train loss: 5.0393 | Validation loss: 5.2432
Epoch  60/100 | Train loss: 4.7650 | Validation loss: 5.0660
Epoch  70/100 | Train loss: 4.7378 | Validation loss: 4.9442
Epoch  80/100 | Train loss: 4.5522 | Validation loss: 4.8587
Epoch  90/100 | Train loss: 4.3681 | Validation loss: 4.7977
Epoch 100/100 | Train loss: 4.3191 | Validation loss: 4.7502
Model saved to model.pth



test this:
made generate.py to test this. What to expect: The output might be incomplete, repetitive, or incorrect. That's normal for a model trained on only 20 examples for 100 updates. This experiment checks the entire pipeline, loading weights, encoding a prompt, predicting tokens, and decoding the result.

Important:
Our current training loop performs only one optimizer update per epoch, so 100 epochs means 100 updates total. Later we'll improve that so the model trains on many batches per epoch.

Result of generate.py:

### Python:

&#x20;    i       iis   i          ie    nm i    s               is    isi is nm i   iismse  m  ue sss   e



Why is it gibberish?
Three likely causes:

1. Only 100 optimizer updates. Each epoch performs just one update on four randomly selected examples. That's very little training for a transformer with 162,533 parameters.
2. Only 20 training examples. After we split, the model sees 18 examples. It has very little data from which to learn the relationship between instructions and code.
3. Our tokenizer is extremely small. It's 357-token vocabulary was learned from a tiny dataset. Common Python structures may be split into awkward pieces, making code generation harder.



Igh I'm moving to bigger dataset, gonna use Google Colab from now, but tests gon be on my laptop.

Important detail: The output contains mostly spaces and individual letters. That suggests the model hasn't yet learned useful next-token patterns, rather than proving there's a bug in generation.







* igh so now, let's try to make it learn on that small dataset but we will do "A neural-guided program synthesizer"
How it works:
Input --> 
Task understanding (Predict intent, inputs, and required operation) -->
Program planner (Select operations: initialize -> iterate -> compare -> return) -->
Python code renderer (Convert the selected operations into valid Python syntax).

The key difference is that we wouldn't train the neural network to invent every character of this function. We'd teach it to choose a structured sequence of operations , and let deterministic cod turn those operations into Python.

For example, a simplified internal representation might be:
\[   
     ("initialize", "largest", "numbers\[0]"), 
     ("iterate", "number", "numbers"), 
     ("compare", "number", ">", "largest"), 
     ("assign", "largest", "number"),
     ("return", "largest")
 ]

This illustrative; we'd need conditional structure around the assignment to represent the algorithm correctly.

NVM, This is not what I want, I'm gonna try to train it on big dataset first then I will find a way to make it work on small dataset.



1. Ok downloaded a new dataset, 
This dataset is cooked af, so many errors in the code, gotta clean this.
Cleaned 2215 examples, and now we have 16397 examples instead of 18612
2. Let's prepare this bigger dataset:
Training: 14757
Validation: 820
Test: 820

3. btw tokenizer is still BPE 
4. prepare the three splits:
train: 14757 examples
validation: 820 examples
test: 820 examples

Raw UTF-8 byte lengths (before BPE tokenization):
train      | median: 416 | p90: 901 | p95: 1184 | max: 21327
validation | median: 418 | p90: 905 | p95: 1167 | max: 18079
test       | median: 416 | p90: 909 | p95: 1190 | max: 13773

Prepared datasets saved to Google Drive.


The median example is only 416 bytes, but a few examples are over 20000 bytes. We shouldn't let those outliers dictate the context windows.

Let's start with a 512 token context window, then check the actual BPE token lengths. Since BPE compresses repeated Python syntax, token lengths will generally be shorter than byte lengths, though not by a fixed amount. 


5. upgrade the tokenizer for larger dataset:
Before running BPE, let's fix a performance bottleneck. Your current encode\_bytes() replays every merge across the entire sequence, which becomes expensive when processing all 16397 examples.

train the real tokenizer:
we'll use 2000 examples and 1500 BPE merges to start. This is a starting configuration, not a guaranteed optimum; we'll inspect compression and token lengths before committing to the model architecture.
 
Training BPE on 2000 examples...
Merges learned: 50, frequency: 3250
Merges learned: 100, frequency: 2000
Merges learned: 150, frequency: 1099
Merges learned: 200, frequency: 806
Merges learned: 250, frequency: 596
Merges learned: 300, frequency: 485
Merges learned: 350, frequency: 408
Merges learned: 400, frequency: 335
Merges learned: 450, frequency: 291
Merges learned: 500, frequency: 249
Merges learned: 550, frequency: 221
Merges learned: 600, frequency: 203
Merges learned: 650, frequency: 186
Merges learned: 700, frequency: 169
Merges learned: 750, frequency: 155
Merges learned: 800, frequency: 144
Merges learned: 850, frequency: 132
Merges learned: 900, frequency: 125
Merges learned: 950, frequency: 117
Merges learned: 1000, frequency: 111
Merges learned: 1050, frequency: 105
Merges learned: 1100, frequency: 99
Merges learned: 1150, frequency: 95
Merges learned: 1200, frequency: 90
Merges learned: 1250, frequency: 86
Merges learned: 1300, frequency: 82
Merges learned: 1350, frequency: 79
Merges learned: 1400, frequency: 75
Merges learned: 1450, frequency: 72
Merges learned: 1500, frequency: 69
Tokenizer saved to tokenizer.json

Actual merges learned: 1500
Vocabulary size: 1757
100 round-trip tests passed!


measure the token lengths:
Vocabulary size: 1757

TRAIN — 14757 examples
Median tokens: 104
90th percentile: 275
95th percentile: 378
99th percentile: 1720
Maximum tokens: 7324
Examples over 512 tokens: 428

VALIDATION — 820 examples
Median tokens: 106
90th percentile: 285
95th percentile: 374
99th percentile: 1113
Maximum tokens: 5914
Examples over 512 tokens: 25

TEST — 820 examples
Median tokens: 104
90th percentile: 272
95th percentile: 398
99th percentile: 1601
Maximum tokens: 4761
Examples over 512 tokens: 25

Length analysis and round-trip checks passed!


what does these mean:
- Vocabulary: 1757 tokens - much smaller than a character-level model.
- Median sequence: about 104 tokens.
- 95% of sequences: around 378 tokens or fewer.
- Long examples: 428 training examples exceed 512 tokens, about 2.9% of the training set.

Let's start with a 512 token context windows. 

IMPORTANT: tokenizer learned merges from only 2000 training examples,  but that's fine for this first version. We kept validation and test examples out of tokenizer training.



6. tokenize the dataset:
now we'll convert the three splits into splits into token ids and save them to google drive. we'll also record where each instruction ends and the Python code begins, so later we can train the model to focus its loss on generating code, rather than merely repeating instructions.

what we doing here: 
- keeps the training, validation , and test data separate.
- skip overly long examples without cutting their code off.
- saves the exact prompt length for future loss masking.
- checks that the tokenizer reconstructs the original text correctly.
- backs up every output file to drive.


Vocabulary size: 1757
Context length: 512

TRAIN
Original examples: 14757
Kept: 14328
Skipped (>512 tokens): 429
Saved: tokenized\_train.json
VALIDATION
Original examples: 820
Kept: 795
Skipped (>512 tokens): 25
Saved: tokenized\_validation.json
TEST
Original examples: 820
Kept: 795
Skipped (>512 tokens): 25
Saved: tokenized\_test.json

All splits tokenized and backed up to Google Drive!

now we have 14328 training examples, plus separate validation and test sets. 


btw attention layer uses causal mask, so each token can attend to earlier tokens but not future ones.


transformer block: pre-layered normalization, causal attention, GELU feed-forward network, and residual connections.


check the model:
Device: cuda
Vocabulary size: 1757
Parameters: 1,310,429
Input shape: (2, 32)
Output shape: (2, 32, 1757)
All outputs finite: True

Model compatibility test passed!


it has 4 layer, 4 layer transformer.

7. learn training batch.

8. after training:
Epoch 1/10 complete | Train loss: 5.5548 | Validation loss: 4.5040 | Time: 30.2s
New best checkpoint saved!

Epoch 10/10 complete | Train loss: 2.3276 | Validation loss: 2.6555 | Time: 31.3s
New best checkpoint saved!
------------------------------------------------------------
Training complete. Best validation loss: 2.6555



9. factorial test:
Device: cuda
Checkpoint epoch: 10
Validation loss: 2.6554526126384737

Generated Python:

def factorial(n):
    if n == 0:
        return 1
    else:
        return n \* factorial(n-1)

but ofc only one test wouldn't prove it has generalized
10. failed test:
prompt: Write a function that adds two numbers
result:
def multiply(num1, num2):
    """
    Find the two number to calculate the num1 = int(num2 = num1)
    num2 = num2
    num2 = num2
    num1 = 0
    num2 = num2

    return num1

it shows the difference between reproducing a familiar pattern and generalizing to a new instruction.

for factorial, the model generated a coherent recursive function. and it generated unrelated multiplication code and then degenerated into repeated, nonsensical statements.

the model has learned some Python structure, but it's not reliably connecting instructions to the correct algorithms yet.

Why this is happening:
- only 10 epochs: the model may need more training, although more epochs alone won't necessarily solve this.
- limited model capacity: 1.31 million parameters is small for learning instruction-following across 14000 examples.
- dataset quality and consistency: examples may use inconsistent function names, formatting, and approaches. 
- greedy decoding: always selecting the highest-probability next token can produce repetitive text. But it doesn't explain the wrong multiply function by itself.
- possible memorization: factorial is a common pattern, so one successful output isn't proof of generalization.


11. test what's the problem:
Epoch   Train loss      Validation loss     
--------------------------------------------
1       5.5548          4.5040              
2       4.0769          3.7607              
3       3.5094          3.4148              
4       3.1753          3.1753              
5       2.9431          3.0252              
6       2.7662          2.9170              
7       2.6234          2.8287              
8       2.5121          2.7626              
9       2.4156          2.6961              
10      2.3276          2.6555              

it improved in every single epoch. we haven't hit an obvious plateau yet.
validation loss fell rom 4.50 to 2.66, a substantial improvement. The widening gap between training and validation loss is worth watching, but there's no clear evidence that we've reached the point where more training is useless.

IMPORTANT: current train.py always initializes a fresh model.

it was only 10 epochs tho.


12. checkpoint:
Checkpoint fields: \['epoch', 'model\_state\_dict', 'optimizer\_state\_dict', 'vocab\_size', 'context\_length', 'embedding\_dim', 'num\_heads', 'num\_layers', 'train\_loss', 'validation\_loss']
Saved epoch: 10
Training loss: 2.327556289087654
Validation loss: 2.6554526126384737
Vocabulary size: 1757
Model dimensions: {'embedding\_dim': 128, 'num\_heads': 4, 'num\_layers': 4, 'context\_length': 512}




13. blin idk
next, we'll train through epoch 20 and lower the learning rate from 0.0003 to 0.00015. Validation loss will tell us whether this helps.

after training 10 more epochs, it looks like it's understanding it bit more, here's the result:

def add\_two\_numbers(a, b):
    """This function takes a two arguments the sum of two numbers."""
    """
    return sum(a + b + str(a + b)


this shows our main problem pretty clearly. 
The model recognized the requested function name, add\_two\_numbers, but failed to generate a vald implementation. It started a generate a valid implementation. It started a docstring, repeated quotation marks, and mixed arithmetic with string conversion.

I think: it has learned some Python syntax and common code patterns, but it hasn't reliably learned to translate instructions into correct algorithms.

Why more epochs might not fix this:
training loss keeps improving while validation loss improves much less. That suggests diminishing returns and possibly increasing overfitting. 

We should investigate the data and model behavior.


Checked the dataset and it does contain the exact kind of example the model needs to learn.


There's this example in the dataset which is pretty similar to the add function test:
 Instruction: Write a function to compute the sum of two numbers in Python

def compute\_sum(a, b):
    return a + b


it's almost the same task as the prompt, yet the model generated invalid Python. So the problem isn't simply that the dataset lacks addition examples.

Few things that stand out:
1. The model has seen the basic pattern. It needs to learn when and how to reproduce it reliably.
2. The training data is noisy. Examples 6 and 10 contain incorrect "optimizations." Training on these can teach the model bad patterns.
3. Tokenizer and context length matter, but we shouldn't assume they're the cause without evidence.
4. Validation loss of about 2.56 doesn't guarantee working code. A model can predict common tokens reasonably well while still making a syntax error that ruins the whole function.

let's check one thing before changing the training setup: whether the exact simple addition example is actually included in the tokenized training data, and whether its target code survives preprocessing.


SELF THOUGHT: I think it executed the factorial example fairly well because the word "factorial" haven't repeated much in the entire dataset while words like "add" or "sum" are repeated multiple times. I tested if it was true by changing the prompt to find palindrome assuming the word "palindrome" haven't appeared much in the dataset, it was working with string but the answer was wrong. also very small details like writing "numbers" instead of "number" changes the whole response of the model.




14. test if the model can generate the sum of two numbers function when its given the instruction in the dataset:

Checkpoint config: {}

--- Model output ---
### Instruction:
Write a function to compute the sum of two numbers in Python

### Python:
def sum(number1, number2): 
   return sum(number1) 

number = sum(number15)
print(numbers)


This shows something important. The model has learned the shape of Python code, but it isn't reliably learning the algorithm itself yet.

It generated a function, used parameters, and wrote a return statement. but return sum(number1) is wrong for adding two numbers. It also continued generating unrelated code afterward.

And because the exact training instruction produced incorrect code, we shouldn't blame generalization alone.

What I think we should do next:
Inspect how the model was trained. 2 things to verify:
1. Loss masking: whether the model is actually learning to predict the code tokens rather than the instruction tokens.
2. Generation setup: whether the prompt and target are handled consistently between training and inference.


after inspecting the training code:
1. Loss making is mostly correct. Training script ignores instruction tokens in the loss and trains on the code continuation. The next-token shift is also implemented.
2. Generation uses the same prompt format. It encodes the instruction followed by ### Python: and then generated code.
3. The model is trained on noisy examples. We already saw several examples in the dataset where the supposed optimization is incorrect.
4. The model isn't reliably reproducing simple patterns. Even the exact training instruction produced an incorrect function. 

The training loop uses the right-padding and ignores padded labels. That is generally appropriate here.

The missing piece is whether the model assigns higher probability to the correct continuation than to its own incorrect continuation. 



15. measure whether it leaned the correct function:
after this:
Might've found an issue. The prompt tokenization doesn't match the beginning of the tokenized full example.

BPE tokenizer can merge characters across the boundary between the prompt and code. That means encoding the prompt separately can produce different tokens from encoding the entire example at once.

Why this matters: if tokenize\_dataset.py calculates prompt\_length by separately encoding the prompt, the training loss mask could start at the wrong token. The model might accidentally train on some instruction tokens or ignore some code tokens.

let's verify this:
after verification: the tokenize\_dataset.py is not the version that produced the current training data.

why: 
1. Pasted script creates tokenized\_dataset.json containing list of token IDs.
2. The actual training script reads tokenized\_train.json, whose examples contain both input\_ids and prompt\_length.
3. The pasted script never calculates prompt\_length, so it can't tell us how the current training script masks instruction tokens.


The BPE boundary mismatch is real, but we need to find where the current prompt\_length values are generated before deciding how to fix it.

after inspecting the current dataset-preparation script: 
We already found that encoding the prompt separately doesn't match the beginning of the fully encoded example. If the current pipeline calculates prompt\_length using len(encode(prompt, merges)), that could cause incorrect loss masking. We need to verify that before changing anything.


inspect the actual stored boundary:
finds the addition example in your real training data and compares its stored prompt\_length with the separately encoded prompt.

Training index: 397
Stored prompt\_length: 12
Separately encoded prompt length: 12
Prefix token IDs match: True

Tokens around stored boundary:
   7: ID= 722 'two '
   8: ID= 868 'numbers '
   9: ID= 308 'in '
  10: ID= 296 'Python'
  11: ID= 356 '\\n\\n### Python:\\n'
  12: ID= 342 'def '
  13: ID= 744 'comp'
  14: ID= 838 'ute'
  15: ID=  95 '\_'
  16: ID= 516 'sum'
  17: ID=  40 '('
  18: ID=  97 'a'
  19: ID=1425 ', b'
  20: ID=1069 '): \\n    '
  21: ID= 644 'return'


good news: the prompt boundary is correct for this example. We can rule out the suspected masking bug here.
- Stored prompt length: 12
- Separately encoded prompt length: 12
- Prefix token IDs match: True
- Token 12 begins the code with def
So the model is receiving the right prompt boundary, and the training loss should include the code tokens rather than the instruction tokens for this example.

What this tells: 
The more likely problems now are the model's limited capacity, noisy training example, and the difficulty of learning reliable code generation from scratch. 


TEST:
how well does the model predict the correct next token across this example?
Code tokens predicted correctly: 11 / 14
Training-example next-token accuracy: 78.6%

Expected code:
def compute\_sum(a, b): 
    return a + b<|endoftext|>



78.6% on a training example is a useful clue. The model predicts 11 of 14 next tokens correctly, but gets 3 wrong. Since it has already trained on this example, we'd ideally want it to reproduce the continuation more reliably.

However, there's an important caveat: 
next\_token accuracy doesn't tell us whether those errors are concentrated in sritical places like a+b, and it doesn't directly measure whether generated code runs.


16. let's inspect which tokens it predicts incorrectly:
 Position | Expected token | Predicted token | Result
-----------------------------------------------------------------
      12 | 'def '               | 'def '               | OK
      13 | 'comp'               | 'sum'                | WRONG
      14 | 'ute'                | 'ute'                | OK
      15 | '\_'                  | '\_'                  | OK
      16 | 'sum'                | 'sum'                | OK
      17 | '('                  | '('                  | OK
      18 | 'a'                  | 'a'                  | OK
      19 | ', b'                | ', b'                | OK
      20 | '): \\n    '          | '):\\n    '           | WRONG
      21 | 'return'             | 'sum'                | WRONG
      22 | ' a '                | ' a '                | OK
      23 | '+ '                 | '+ '                 | OK
      24 | 'b'                  | 'b'                  | OK
      25 | '<|endoftext|>'      | '<|endoftext|>'      | OK


Arithmetic pattern itself isn't the man obstacle in this example. The model has learned it, but it doesn't reliably choose the correct continuation.


17. let's compare the model's training loss against validation loss over time:
This will help us see whether the model is still learning useful patterns or mainly fitting its training data.

Epoch |  Train loss |   Val loss
------------------------------------
    1 |      5.5548 |     4.5040
    2 |      4.0769 |     3.7607
    3 |      3.5094 |     3.4148
    4 |      3.1753 |     3.1753
    5 |      2.9431 |     3.0252
    6 |      2.7662 |     2.9170
    7 |      2.6234 |     2.8287
    8 |      2.5121 |     2.7626
    9 |      2.4156 |     2.6961
   10 |      2.3276 |     2.6555
   11 |      2.1633 |     2.5894
   12 |      2.1152 |     2.5791
   13 |      2.0750 |     2.5704
   14 |      2.0363 |     2.5678
   15 |      2.0031 |     2.5715
   16 |      1.9721 |     2.5712
   17 |      1.9399 |     2.5713
   18 |      1.9145 |     2.5618
   19 |      1.8884 |     2.5625
   20 |      1.8579 |     2.5638


Training is working, but it's hitting diminishing returns.



