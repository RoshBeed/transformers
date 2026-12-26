# transformer

My NumPy implementations of [Transformer][paper], [BERT][bert-paper],
[GPT][gpt-paper], and [ALBEF][albef-paper].

Each script initialises random weights and prints its output shapes:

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

**ALBEF** aligns images and captions with a contrastive score, then fuses them with
cross-attention for image-text matching and masked language modelling:

<img src="docs/figures/albef.svg" alt="ALBEF architecture with image, text and fusion encoders, residual connections, a contrastive similarity branch and matching and masked-token heads" width="833">

```python
def albef(images, captions, masked_captions, masked_positions):
    z = np.stack([image_encoder(image) for image in images])
    y = np.stack([text_encoder(caption) for caption in captions])

    # Align: compare every image with every caption, using only their [CLS] vectors.
    similarities = image_projection(z[:, 0]) @ text_projection(y[:, 0]).T / w["temperature"]

    # Fuse: caption i reads image i.
    fused = np.stack([fusion_encoder(y_i, z_i) for y_i, z_i in zip(y, z)])
    match_probabilities = image_text_matching(fused[:, 0])

    # The masked captions need their own pass through both text stages.
    fused = np.stack([fusion_encoder(text_encoder(caption), z_i) for caption, z_i in zip(masked_captions, z)])
    masked_probabilities = masked_lm(fused[:, masked_positions])
    return similarities, match_probabilities, masked_probabilities
```

This is the forward pass only. The losses, hard negatives, queue and momentum model
belong to training and are left out.

[paper]: https://arxiv.org/abs/1706.03762
[bert-paper]: https://arxiv.org/abs/1810.04805
[albef-paper]: https://arxiv.org/abs/2107.07651
[gpt-paper]: https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
