# Tokenization and BPE

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> Every LLM sees text as a sequence of integer token IDs. Tokenization sets the vocabulary size, the sequence length, the cost per request, and many odd model behaviors, and byte-pair encoding is a common from-scratch coding question.

## What it is
A **tokenizer** maps text to a sequence of IDs from a fixed vocabulary and back. Word-level vocabularies cannot cover rare words, and character-level ones make sequences very long. **Subword** tokenizers sit in between: common words become one token, rare words split into pieces.

The main families:
- **Byte-pair encoding (BPE):** start from characters or bytes and repeatedly merge the most frequent adjacent pair. GPT-style models use **byte-level BPE**, which starts from the 256 byte values, so any string can be encoded and there is no unknown token.
- **WordPiece** (BERT): like BPE, but merges the pair that most increases training-data likelihood.
- **Unigram language model** (often through SentencePiece): start from a large vocabulary and prune pieces that least reduce likelihood. SentencePiece treats the input as a raw stream, including spaces, so it works for languages without whitespace.

## The algorithm
**Training BPE:**
1. Pre-tokenize the corpus (for example, split on whitespace and punctuation with a regex) and count each word.
2. Represent each word as a sequence of base symbols (bytes or characters).
3. Count every adjacent symbol pair, weighted by word frequency.
4. Merge the most frequent pair into a new symbol, record the merge, and update the counts. Break ties deterministically.
5. Repeat until the vocabulary reaches the target size (32K to 256K in modern LLMs).

**Encoding new text:** pre-tokenize the same way, then apply the learned merges **in the order they were learned** (lowest rank first) until no merge applies. Map the resulting symbols to IDs. Decoding concatenates the byte strings and decodes UTF-8.

**Special tokens** such as `<|begin_of_text|>`, end-of-turn markers, and tool-call delimiters are added outside the merge process. Chat templates use them to mark roles.

## What you should be able to write
- BPE training and deterministic encoding of unseen words ([answer](../../MLC/problems/language_models/byte_pair_encoding.py), AIC-LLM-003).
- A byte-level encode/decode round trip that handles any Unicode string.
- Padding a batch of token sequences with an attention mask ([answer](../../MLC/problems/language_models/padded_batches.py), AIC-LLM-008).

## Key trade-offs and focus points
- **Vocabulary size.** A larger vocabulary shortens sequences (cheaper attention, more text per context window) but grows the embedding and output layers and leaves rare tokens undertrained.
- **Multilingual cost.** A tokenizer trained mostly on English splits other languages, especially non-Latin scripts, into many more tokens. The same sentence can cost several times more and use more of the context window.
- **Arithmetic and spelling.** Numbers split inconsistently (for example, "1234" might be one token or two), which hurts arithmetic. Some tokenizers split digits individually for this reason. Models also struggle to count letters because they never see individual characters.
- **Whitespace and code.** How spaces and indentation are tokenized has a large effect on code efficiency.
- **Glitch tokens.** Tokens that were frequent in the tokenizer's training data but rare in the model's training data get poor embeddings and can cause strange outputs.
- **Changing tokenizers** requires retraining or at least re-learning embeddings, so it is rarely done after pretraining.
- **Tokenizer-free models.** Byte-level and patch-based models remove the fixed vocabulary at the cost of longer sequences. They are an active research area.

## Questions to ask the interviewer
- Is the vocabulary built from bytes or characters? Is pre-tokenization required?
- How should ties between equally frequent pairs be broken?
- Should encoding match a reference implementation exactly?
- Are special tokens or a chat template in scope?

## Common interview questions
- Implement BPE training and encoding from scratch.
- Why byte-level BPE instead of character-level BPE?
- How does vocabulary size affect model size, speed, and quality?
- Why do LLMs struggle with arithmetic and counting letters?
- Why does the same prompt cost more in some languages?
- What are special tokens and chat templates for?

## Further reading
- [Neural Machine Translation of Rare Words with Subword Units (Sennrich et al., 2015)](https://arxiv.org/abs/1508.07909)
- [SentencePiece (Kudo and Richardson, 2018)](https://arxiv.org/abs/1808.06226)
- [Language Model Tokenizers Introduce Unfairness Between Languages (Petrov et al., 2023)](https://arxiv.org/abs/2305.15425)
- [minbpe: minimal BPE implementation (Andrej Karpathy)](https://github.com/karpathy/minbpe) and the companion lecture in [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)
