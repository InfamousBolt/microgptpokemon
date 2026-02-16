# MicroGPT Pokemon Classifier

A Pokemon name classifier built from scratch in pure Python — no PyTorch, no NumPy, no dependencies.

Built on top of [Andrej Karpathy's MicroGPT](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95), this extends the minimal GPT with **LoRA fine-tuning** and a **binary classification head** to determine if a name sounds like a Pokemon or not.

## What's Inside

- **Scalar-level autograd engine** — a `Value` class that tracks every operation and backpropagates gradients one scalar at a time
- **GPT-2 style architecture** — token/position embeddings, multi-head causal self-attention, RMSNorm, MLP blocks
- **LoRA (Low-Rank Adaptation)** — rank-4 decomposition matrices on Q and V attention projections for parameter-efficient fine-tuning
- **Classification head** — projects the final hidden state through a sigmoid for binary output

## Architecture

```
Input name
    → Tokenize (character-level)
    → Token + Position Embeddings
    → RMSNorm
    → Multi-Head Attention (with LoRA on Q, V)
    → MLP Block (ReLU activation)
    → Final hidden state
    → Classification Head (linear → sigmoid)
    → Pokemon probability
```

## Hyperparameters

| Parameter           | Value |
| ------------------- | ----- |
| Embedding dim       | 16    |
| Attention heads     | 4     |
| Layers              | 1     |
| Max sequence length | 20    |
| LoRA rank           | 4     |
| Learning rate       | 0.005 |
| Optimizer           | Adam  |

## Training Data

- **Positive**: 360 Pokemon names (Generations I-III)
- **Negative**: 323 human names
- **Epochs**: 3 passes over the balanced dataset

## Usage

```bash
python microgptpokemon.py
```

The script will:

1. Train the classifier (prints loss and accuracy per epoch)
2. Run inference on test sets (known Pokemon, human names, made-up names)
3. Enter interactive mode where you can type any name to classify

## Example Output

```
--- Known Pokemon names ---
  pikachu         |  92.3% | ████████████████████████████   | Pokémon!
  charizard       |  88.7% | ██████████████████████████     | Pokémon!

--- Human names ---
  james           |  12.1% | ███                            | Not Pokémon
  sarah           |   8.4% | ██                             | Not Pokémon

--- Made-up names ---
  flamewing       |  74.2% | ██████████████████████         | Pokémon!
  john            |   5.6% | █                              | Not Pokémon
```

## How LoRA Works Here

Instead of updating the full `n_embd x n_embd` weight matrices, LoRA adds a low-rank correction:

```
output = W @ x + A @ (B @ x)
```

- `B` (rank x n_embd) projects the input down to `rank` dimensions
- `A` (n_embd x rank) projects back up
- Only `2 * n_embd * rank` new parameters instead of `n_embd^2`

Applied to Q and V projections in attention — the standard LoRA setup.

## Acknowledgments

Based on [MicroGPT](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) by Andrej Karpathy — one of the best pieces of educational ML code out there.
