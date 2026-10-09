# transformer

My naive implementation of [Attention Is All You Need][paper] in numpy — the forward
pass, one sequence at a time, no training. It follows the equations rather than the
optimised form, so the `h` heads are `h` separate projections concatenated before
`W^O` and `Q`, `K` and `V` get their own matmuls, where an implementation built to
run fast would fuse each into one matrix.

```console
python transformer.py
(8, 64) (8, 64) (8, 32)
```

Encoder output, decoder output, and a distribution over the vocabulary for each
position.

[paper]: https://arxiv.org/abs/1706.03762

## Interpretation

§3.1 says layer normalization and cites Ba et al. This follows the citation, so each
of the 30 normalizations has a learned gain and bias — read §3.1 on its own and
`layer_norm` ends up with no parameters at all.

§5.4 names two places for dropout: each sublayer's output before the residual add,
and the sum of the embeddings and the positional encodings. tensor2tensor also drops
the attention weights and the FFN hidden layer, which the paper never mentions. This
follows the text, so it won't match implementations that include them.

## Scope

All of §3, nothing from §5 onward. `d_model`, `d_ff` and the vocabulary are scaled
down from Table 3 so a forward pass is instant, with `d_k = d_v = d_model / h` and
`d_ff = 4 · d_model` intact; `N`, `h` and `P_drop` are the paper's. No batch
dimension and no padding mask, which are only useful together.

## Running it

```shell
uv venv
uv pip install -r requirements.txt
.venv/bin/python transformer.py
```
