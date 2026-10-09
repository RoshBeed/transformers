# transformer

My naive implementation of [Attention Is All You Need][paper] in numpy — the forward
pass, one sequence at a time, no training. Written to follow the equations rather
than to run fast, so it reads closer to the paper than to the paper's own code.

```console
python transformer.py
(8, 64) (8, 64) (8, 32)
```

Encoder output, decoder output, and a distribution over the vocabulary for each
position.

[paper]: https://arxiv.org/abs/1706.03762

## Unfused on purpose

The `h` heads are `h` separate projections concatenated before `W^O`, not one wide
matrix pulled apart by a reshape, and `Q`, `K` and `V` get three matmuls rather than
one. The fused forms are faster and arithmetically identical, but their reshape is
shape-correct whichever axis it splits — split the sequence instead of the feature
dimension and the heads partition the tokens rather than the features, the output
shape is still right, and nothing raises. Projections written out per head can't
express that.

## Where the paper leaves it to you

§3.1 says layer normalization and cites Ba et al. Follow the citation and each of the
30 normalizations carries a learned gain and bias; go by §3.1 alone and `layer_norm`
ends up with no parameters at all.

§5.4 names two places for dropout — each sublayer's output before the residual add,
and the sum of the embeddings and the positional encodings. tensor2tensor also drops
the attention weights and the FFN hidden layer, which the paper never mentions. I
followed the text, so this won't match implementations that include them.

The causal mask is not part of attention: two of the three applications in §3.2.3
are unmasked. §3.1 places it on the decoder's self-attention sublayer, so that is
where it is built.

## Scope

All of §3, nothing from §5 onward. `d_model`, `d_ff` and the vocabulary are scaled
down from Table 3 so a forward pass is instant, with `d_k = d_v = d_model / h` and
`d_ff = 4 · d_model` intact; `N`, `h` and `P_drop` are the paper's. No batch
dimension and no padding mask, which are only useful together.

## Running it

```shell
uv venv --python 3.13 .venv
uv pip install -r requirements.txt
.venv/bin/python transformer.py
```

numpy 2.5.3 is a floor rather than a preference — 2.0.2 against Apple Accelerate
throws spurious divide-by-zero warnings out of every matmul, on finite inputs with
finite results.
