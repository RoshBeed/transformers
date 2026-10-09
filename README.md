# transformer

My naive implementation of [Attention Is All You Need][paper] in numpy. Forward pass
only, one sequence at a time, no training. It follows the equations rather than the
optimised form, so the `h` heads are `h` separate projections concatenated before
`W^O` and `Q`, `K` and `V` get their own matmuls, where an implementation built to
run fast would fuse each into one matrix.

```shell
uv run transformer.py
```

[paper]: https://arxiv.org/abs/1706.03762

## Layout

`transformer.py` is four sections: dimensions and parameters, helpers, layers,
forward pass. Each helper is one operation the paper names.

| helper | paper |
| --- | --- |
| `scaled_dot_product_attention` | §3.2.1, eq. 1 |
| `multi_head_attention` | §3.2.2 |
| `ffn` | §3.3, eq. 2 |
| `add_and_norm`, `layer_norm` | §3.1 |
| `subsequent_mask` | §3.2.3 |
| `embed`, `output_probabilities` | §3.4 |
| `positional_encoding` | §3.5 |
| `dropout` | §5.4 |

A sublayer is three lines. `encoder_layer` is two of them, `decoder_layer` three:

```python
residual, x = x, multi_head_attention(x, x, x, W_Q_self, W_K_self, W_V_self, W_O_self)
x = dropout(x)
x = add_and_norm(residual, x, gain_self, bias_self)
```

## Conventions

Hyperparameters and weights are module-level variables, so `d_k` in the code is
`d_k` in the paper. Weights are one array per name indexed by layer:
`W_Q_self_enc[layer]` is that layer's query projections for encoder self-attention,
shaped `(h, d_model, d_k)`.

There are no `Linear` or `ReLU` wrappers. `x @ W_1 + b_1` and `np.maximum(0, x)` are
already the clearest way to write those, and wrapping them would hide which
projections carry a bias (`W_1`, `W_2`) and which don't (`W_Q`, `W_K`, `W_V`, `W_O`).

## Dropout

§5.4 names two places for dropout: each sublayer's output before the residual add,
and the sum of the embeddings and the positional encodings. tensor2tensor also drops
the attention weights and the FFN hidden layer, which the paper never mentions. This
has the two the paper names, so it won't match implementations that include the
others.

## Scope

All of §3, nothing from §5 onward. Dimensions are the base model's from Table 3.
`training` gates dropout and defaults to `False`, so a forward pass is deterministic.
No batch dimension and no padding mask, which are only useful together.
