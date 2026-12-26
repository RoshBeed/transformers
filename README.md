# transformer

My NumPy implementations of [Transformer][paper], [BERT][bert-paper],
[GPT][gpt-paper], and [ALBEF][albef-paper].

Each script initialises random weights and prints its output shapes or losses:

```shell
uv run transformer.py
uv run bert.py
uv run gpt.py
uv run albef.py
```

**Transformer** predicts the next output token for sequence-to-sequence tasks
such as translation:

<img src="docs/figures/transformer.svg" alt="Transformer architecture with encoder, decoder, residual connections and positional encodings" width="707">

```python
def transformer(inputs, outputs_shifted_right=np.array([hp["bos_id"]])):
    x = token_embedding(inputs) + positional_encoding(len(inputs))
    x = dropout(x)
    z = encoder(x)

    y = token_embedding(outputs_shifted_right) + positional_encoding(len(outputs_shifted_right))
    y = dropout(y)
    y = decoder(y, z)
    logits = linear(y)
    return softmax(logits)
```

**BERT** pre-training uses masked language modelling and next-sentence prediction:

<img src="docs/figures/bert.svg" alt="BERT architecture with an expanded encoder, residual connections and both pre-training heads" width="707">

```python
def bert(inputs, segment_ids, masked_positions):
    x = token_embedding(inputs) + position_embedding(len(inputs)) + segment_embedding(segment_ids)
    x = layer_norm(x, "embed")
    x = dropout(x)
    z = encoder(x)

    masked_probabilities = masked_lm(z[masked_positions])
    next_sentence_probabilities = next_sentence(z[0])
    return masked_probabilities, next_sentence_probabilities
```

**GPT** pre-training uses next-token prediction (causal language modelling):

<img src="docs/figures/gpt.svg" alt="GPT (2018) architecture with a causal decoder, residual connections and next-token prediction head" width="357">

```python
def gpt(inputs):
    x = token_embedding(inputs) + position_embedding(len(inputs))
    y = decoder(x)
    logits = linear(y)
    return softmax(logits)
```

**ALBEF** pre-training aligns images and texts with a contrastive loss, then fuses them
with cross-attention for image-text matching and masked language modelling. In outline:

<img src="docs/figures/albef-overview.svg" alt="ALBEF overview: image and text encoders feed a contrastive loss and a fusion encoder, which feeds matching and masked-token losses, with soft targets from a momentum model" width="665">

The three encoders in detail:

<img src="docs/figures/albef.svg" alt="ALBEF architecture with an image encoder, a text encoder and a fusion encoder that reads the image through cross-attention" width="833">

The three losses in detail. The contrastive and masked-token losses also use the momentum
model:

<img src="docs/figures/albef-losses.svg" alt="ALBEF's contrastive, matching and masked-token losses, with the momentum model, queue and hard negative sampling" width="833">

Everything in one diagram, with the momentum model as a shadow behind the main model:

<img src="docs/figures/albef-all-in-one-shadow.svg" alt="The whole ALBEF pre-training step in one diagram, with the momentum model as a dashed shadow behind the main model" width="1120">

The same, with the momentum model drawn out in full:

<img src="docs/figures/albef-all-in-one.svg" alt="The whole ALBEF pre-training step in one diagram, with the main model and the momentum model side by side" width="1120">

The script runs the whole training step except backpropagation:

```python
def albef(images, captions):
    z, y, I_e, T_e = align(images, captions)
    momentum_update()
    z_m, _, I_m, T_m = momentum_model(align, images, captions)

    loss_itc, similarities_i, similarities_t = contrastive_loss(I_e, T_e, I_m, T_m)
    update_queue(I_m, T_m)
    loss_itm = matching_loss(y, z, similarities_i, similarities_t)
    loss_mlm = masked_lm_loss(captions, z, z_m)
    return loss_itc, loss_itm, loss_mlm
```

- **Momentum model:** a second set of weights that runs the same forward pass and never
  gets gradients. Each step moves it slightly towards the main model.
- **Soft targets:** its predictions are mixed with the one-hot labels, so the contrastive
  and masked-token losses are general cross-entropy, not just negative log likelihood.
- **Queue:** its image and text vectors from earlier batches give the contrastive loss
  more to compare against. Without the queue and the momentum model, this is CLIP's loss.
- **Hard negatives:** the matching loss samples wrong pairs that score as similar.

Without backpropagation the main weights never change, so here the momentum model stays
equal to them.

[paper]: https://arxiv.org/abs/1706.03762
[bert-paper]: https://arxiv.org/abs/1810.04805
[albef-paper]: https://arxiv.org/abs/2107.07651
[gpt-paper]: https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
