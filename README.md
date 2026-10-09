# transformer

My naive implementation of [Attention Is All You Need][paper] in numpy. Forward pass
only, one sequence at a time, no training. It follows the equations rather than the
optimised form, so the `h` heads are `h` separate projections concatenated before
`W^O` and `Q`, `K` and `V` get their own matmuls, where an implementation built to
run fast would fuse each into one matrix.

[paper]: https://arxiv.org/abs/1706.03762

## The code

Hyperparameters and weights are module-level variables, so `d_k` in the code is `d_k`
in the paper and the functions read the way the equations do. Weights are one array
per name indexed by layer: `W_Q_self_enc[layer]` is that layer's query projections
for encoder self-attention, shaped `(h, d_model, d_k)`.

The helpers are one per operation the paper names: `scaled_dot_product_attention`,
`multi_head_attention`, `ffn`, `add_and_norm`, `layer_norm`, `positional_encoding`,
`subsequent_mask`, `embed`, `output_probabilities`. There are no `Linear` or `ReLU`
wrappers, since `x @ W_1 + b_1` and `np.maximum(0, x)` are already the clearest way
to write those, and wrapping them would hide which projections carry a bias (`W_1`
and `W_2`) and which don't (`W_Q`, `W_K`, `W_V`, `W_O`).

The paper doesn't specify an initialisation. `init_weight` draws from
`normal(0, 1/sqrt(fan_in))`, taking fan-in as the second-to-last dimension so one
call builds a whole `N`-layer stack. The scale carries more weight than it looks:
unscaled weights make the values reaching each softmax large enough to saturate it,
every head reduces to copying a single position, and the token representations are
indistinguishable by the last layer. Same reasoning as the `1/sqrt(d_k)` inside
attention.

`training` gates dropout and defaults to `False`, so a forward pass is deterministic.

## Dropout

§5.4 names two places for dropout: each sublayer's output before the residual add,
and the sum of the embeddings and the positional encodings. tensor2tensor also drops
the attention weights and the FFN hidden layer, which the paper never mentions. This
has the two the paper names, so it won't match implementations that include the
others.

## Scope

All of §3, nothing from §5 onward. The dimensions are the base model's from Table 3.
No batch dimension and no padding mask, which are only useful together.

## Running it

```shell
uv run transformer.py
```
