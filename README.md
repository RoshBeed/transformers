# transformer

My naive implementation of [Attention Is All You Need][paper] in numpy. Forward pass
only, one sequence at a time, no training.

It follows the equations rather than the optimised form: the `h` heads are `h`
separate projections concatenated before `W^O`, and `Q`, `K` and `V` each get their
own matmul, where an implementation built for speed would fuse them into single
matrices.

```shell
uv run transformer.py
```

[paper]: https://arxiv.org/abs/1706.03762

## The code

`transformer.py` is four sections: dimensions and parameters, helpers, layers,
forward pass.

| code | paper |
| --- | --- |
| `encoder_layer`, `decoder_layer`, `add_and_norm` | §3.1 |
| `scaled_dot_product_attention` | §3.2.1 |
| `multi_head_attention` | §3.2.2 |
| `subsequent_mask` | §3.2.3 |
| `ffn` | §3.3 |
| `embed`, `output_probabilities` | §3.4 |
| `positional_encoding` | §3.5 |
| `dropout` | §5.4 |

Every sublayer is `LayerNorm(x + Dropout(Sublayer(x)))`:

```python
residual, x = x, multi_head_attention(x, x, x, W_Q_self, W_K_self, W_V_self, W_O_self)
x = dropout(x)
x = add_and_norm(residual, x, gain_self, bias_self)
```

Hyperparameters and weights are plain variables, so `d_k` in the code is `d_k` in the
paper. Weights are indexed by layer: `W_Q_self_enc[layer]` holds that layer's `h`
query projections of `d_model × d_k`.

## Dropout

§5.4 names two places for dropout: each sublayer's output before the residual add,
and the sum of the embeddings and the positional encodings. tensor2tensor also drops
the attention weights and the FFN hidden layer, which the paper never mentions. This
has only the two, so it won't match implementations that include the others.

## Scope

All of §3, nothing from §5 onward. Dimensions are the base model's from Table 3. No
batch dimension and no padding mask.
