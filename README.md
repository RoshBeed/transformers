# transformer

A naive forward pass of the Transformer from [Attention Is All You Need][paper]
(Vaswani et al., 2017), in numpy, written to follow the paper rather than to run fast.

```console
python transformer.py
(8, 64) (8, 64) (8, 32)
```

Those are the encoder output `z`, the decoder output `y`, and the per-position
distribution over the vocabulary. 154 lines, numpy as the only dependency.

[paper]: https://arxiv.org/abs/1706.03762

## Naive on purpose

Every shortcut a real implementation takes has been left out, because each one
hides something the paper shows.

- **The `h` heads are `h` separate projections.** `W_Q` is a list of `h` matrices of
  `d_model × d_k`, used in `h` independent attention calls that `np.concatenate`
  before `W^O` — which is `Concat(head_1, …, head_h) W^O` as written. Real
  implementations pack the heads into one matrix and recover them with a reshape;
  that is faster and numerically identical, but the reshape is easy to get wrong and
  has no counterpart in the paper.
- **`Q`, `K` and `V` get three separate matmuls.** The usual trick is to stack
  `W^Q`, `W^K` and `W^V` into one matrix and slice the result. Here each projection
  is its own multiply, so the three appear where the equation puts them.
- **No batch dimension.** One sequence at a time, so every array is `(n, d_model)`
  and the attention matrix is plainly `(n, n)`.
- **No fused kernels, no vectorized layer loop.** `N` layers is a Python `for`.

The cost is roughly `3 × h × N` small matmuls where a tuned version would do a
handful of large ones. At these sizes it is instant; at real sizes it would not be.

## Reading it

Five sections, in dependency order:

| section | what |
| --- | --- |
| `import numpy as np` | the only dependency |
| `1. Dimensions & Parameters` | every hyperparameter, then every weight |
| `2. Helpers` | one function per box in Figure 1 |
| `3. Layers` | `encoder_layer`, `decoder_layer`, and the two stacks |
| `4. Forward Pass` | `embed`, `encoder`, `decoder`, `output_probabilities` |

Hyperparameters and weights are module-level variables, so `d_k` in the code is the
`d_k` in the paper and the functions read like the equations. Weights are one list
per name, indexed by layer: `W_Q_self_enc[layer]` is layer `layer`'s query
projections for encoder self-attention.

A layer is its sublayers, each wrapped in `LayerNorm(x + Dropout(Sublayer(x)))`:

```python
residual, x = x, multi_head_attention(x, x, x, W_Q_self, W_K_self, W_V_self, W_O_self)
x = dropout(x)
x = add_and_norm(residual, x, gain_self, bias_self)
```

Three lines per sublayer, twice for an encoder layer and three times for a decoder
layer. Self-attention passes `(x, x, x)` and cross-attention passes `(y, z, z)`,
which is §3.2.3's distinction visible at the call site.

## What is implemented

All of §3, the model architecture:

- Input and output embeddings scaled by `√d_model`, weight-tied to the pre-softmax
  linear (§3.4) — one `E` does all three jobs, so the output projection is `E.T`
- Sinusoidal positional encoding, `positional_encoding` (§3.5), checked elementwise
  against the paper's two formulas
- `N` encoder layers: self-attention, feed-forward (§3.1)
- `N` decoder layers: masked self-attention, encoder-decoder attention, feed-forward
- `scaled_dot_product_attention` with an optional mask (§3.2.1, and Figure 2's
  "Mask (opt.)" — masked attention is this same function with a mask supplied, not a
  separate code path). `subsequent_mask` builds §3.2.3's lower-triangular allow
  matrix, and `decoder_layer` builds it, since §3.1 puts the masking on the decoder
- Multi-head attention, `h` heads (§3.2.2)
- Position-wise feed-forward network, eq. 2 (§3.3)
- Residual connection and `layer_norm` around every sublayer, with learnable gain and
  bias (the paper cites Ba et al., whose layer normalization scales and shifts)
- Dropout in the two places §5.4 names: on each sublayer's output before the residual
  add, and on the sum of embeddings and positional encodings in both stacks — 32
  applications in a forward pass, gated on `training`

697,856 parameters at the default dimensions, 30 layer normalizations.

## What is not

Nothing from §5 onward exists. There is no loss, no gradients, no Adam with the
`d_model^-0.5 · min(step^-0.5, step · warmup^-1.5)` schedule, no label smoothing, no
shifting the target right by one, no beam search, no tokenizer. `training` is already
threaded through `dropout` waiting for a training loop.

Two structural gaps worth knowing: there is **no batch dimension** and **no padding
mask**, and you need both the moment sequences of different lengths share a batch.

The original tensor2tensor code also dropped out the attention weights and the FFN
hidden layer. Neither appears in §5.4, so neither is here — which means numbers will
not match reference implementations that include them.

## Dimensions

`transformer.py` runs at a fraction of the paper's base model so a forward pass is
instant. The ratios that matter are preserved: `d_k = d_v = d_model / h` and
`d_ff = 4 · d_model`.

| | here | paper base (Table 3) |
| --- | --- | --- |
| `N` | 6 | 6 |
| `h` | 8 | 8 |
| `P_drop` | 0.1 | 0.1 |
| `d_model` | 64 | 512 |
| `d_ff` | 256 | 2048 |
| `d_k`, `d_v` | 8 | 64 |
| `d_vocab` | 32 | ~37000 |
| `n` | 8 | — |

Changing them is editing the five numbers at the top of section 1. 18 configurations
have been exercised, from `d_model=2` to `512` and `h=1` to `64`. `d_model` must be
divisible by `h` — asserted, because otherwise the floor division silently drops the
dimensions that never reach a head.

## Naming

Paper symbols are used verbatim where the paper gives one: `n`, `d_model`, `h`, `N`,
`d_k`, `d_v`, `d_ff`, `P_drop`, `Q`/`K`/`V`, `W_Q`/`W_K`/`W_V`/`W_O` (the paper's
`W_i^Q` etc., with the list index as `i`), `W_1`/`b_1`/`W_2`/`b_2`, `PE`, `pos`, `i`,
and `z` for the encoder output.

Seven names are inventions, because the paper names none of them: `d_vocab`, `E`,
`PE_base` (the literal 10000 of §3.5), `eps`, `gain`/`bias` (Ba et al. calls them
that in prose but writes `g` and `b`, and `b` would collide with `b_1`/`b_2`),
`training`, and `init_weight` — the paper does not specify an initialization. This
one uses `normal(0, 1/√fan_in)`, the same scaling logic as the `1/√d_k` inside
attention: without it the softmax saturates to a hard argmax and all token
representations collapse to one vector by layer 6.

Module weights read `<paper name>_<sublayer>_<stack>`, so `W_Q_cross_dec`. Layer
parameters name the sublayer but not the stack, which the function itself supplies.
A suffix is dropped only where the paper name already implies it: `W_1_enc` needs no
`_ffn` because `W_1` exists only in the FFN, while `gain_ffn_enc` does.

## Requirements

Python 3.13 and numpy 2.5.3 (`requirements.txt`). The numpy floor matters: 2.0.2
linked against Apple Accelerate emits spurious divide-by-zero and overflow
`RuntimeWarning`s from every matmul, on finite inputs with finite results.

```shell
uv venv --python 3.13 .venv
uv pip install -r requirements.txt
.venv/bin/python transformer.py
```
