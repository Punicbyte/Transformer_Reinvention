# NeutralEdit

A from-scratch encoder-decoder Transformer that rewrites subjectively worded Wikipedia sentences into more neutral revisions.

## Overview

NeutralEdit was built to understand Transformer internals rather than rely on high-level model APIs. The architecture was implemented manually in PyTorch and trained from randomly initialized weights on the Wiki Neutrality Corpus.

The project includes:

- byte-level BPE tokenization
- sinusoidal positional encoding
- padding and causal masks
- scaled dot-product attention
- multi-head self-attention and cross-attention
- encoder and decoder stacks
- teacher-forced training
- greedy autoregressive generation
- Q, K, V, and cross-attention visualizations

The implementation does not use `nn.Transformer`, `nn.MultiheadAttention`, pretrained models, or external language-model APIs.

## Model

- 3 encoder layers
- 3 decoder layers
- 256-dimensional hidden states
- 8 attention heads
- approximately 13.7 million trainable parameters

## Results

The model reached approximately:

- 91.3% validation token accuracy
- 91.5% test token accuracy
- 0.905 mean prediction-reference similarity on a small generation sample

The cross-attention visualization shows a strong source-to-target alignment, consistent with the dataset’s minimal-edit rewriting task.

## Limitations

Token accuracy and textual similarity do not directly measure neutrality. Because many target sentences differ only slightly from their sources, copying can produce strong scores. Future evaluation should include a copy baseline and human judgments of neutrality, fluency, and factual preservation.

## Stack

Python, PyTorch, Hugging Face Tokenizers, Pandas, NumPy, and Matplotlib.