# transformer

My NumPy implementations of well-known Transformer models. Each one is a single script
that initialises random weights, runs a forward pass and prints its output shapes or losses.

## Contents

| Model | Trained to | Script | Paper |
| --- | --- | --- | --- |
| [Transformer](#transformer-1) | Predict the next output token, e.g. for translation | [`transformer.py`](transformer.py) | [2017][paper] |
| [BERT](#bert) | Fill in masked words and spot consecutive sentences | [`bert.py`](bert.py) | [2018][bert-paper] |
| [GPT](#gpt) | Predict the next token | [`gpt.py`](gpt.py) | [2018][gpt-paper] |
| [CLIP](#clip) | Match images with texts | [`clip.py`](clip.py) | [2021][clip-paper] |
| [ALBEF](#albef) | Match images with texts, then fuse them | [`albef.py`](albef.py) | [2021][albef-paper] |

## Usage

Run any script with [uv](https://docs.astral.sh/uv/):

```shell
uv run transformer.py
```

Run the tests:

```shell
uv run python -m unittest discover -s tests
```

## Transformer

Predicts the next output token for sequence-to-sequence tasks such as translation.

<details>
<summary>Diagram</summary>

<img src="docs/figures/transformer.svg" alt="Transformer architecture with encoder, decoder, residual connections and positional encodings" width="707">

</details>

<details>
<summary>Code</summary>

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

</details>

## BERT

Pre-training uses masked language modelling and next-sentence prediction.

<details>
<summary>Diagram</summary>

<img src="docs/figures/bert.svg" alt="BERT architecture with an expanded encoder, residual connections and both pre-training heads" width="707">

</details>

<details>
<summary>Code</summary>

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

</details>

## GPT

Pre-training uses next-token prediction (causal language modelling).

<details>
<summary>Diagram</summary>

<img src="docs/figures/gpt.svg" alt="GPT (2018) architecture with a causal decoder, residual connections and next-token prediction head" width="357">

</details>

<details>
<summary>Code</summary>

```python
def gpt(inputs):
    x = token_embedding(inputs) + position_embedding(len(inputs))
    y = decoder(x)
    logits = linear(y)
    return softmax(logits)
```

</details>

## CLIP

Pre-training uses a symmetric contrastive loss over a batch of image–text pairs. The image
and text encoders are stand-ins: the inputs are their pooled output features.

<details>
<summary>Diagram</summary>

<img src="docs/figures/clip.svg" alt="CLIP pre-training with image and text encoders, linear projections, L2 normalisation, temperature-scaled cosine similarities and a symmetric cross-entropy loss" width="520">

</details>

<details>
<summary>Code</summary>

```python
def clip(image_features, text_features):
    I_e = image_projection(image_features)
    T_e = text_projection(text_features)
    return I_e @ T_e.T * logit_scale()

def clip_loss(logits):
    labels = np.arange(len(logits))
    loss_i = -log_softmax(logits, axis=1)[labels, labels].mean()  # image -> text
    loss_t = -log_softmax(logits, axis=0)[labels, labels].mean()  # text -> image
    return (loss_i + loss_t) / 2
```

</details>

## ALBEF

Pre-training aligns images and texts with a contrastive loss, then fuses them with
cross-attention for image-text matching and masked language modelling. A momentum model, a
moving average of the main one, provides soft targets.

<details>
<summary>Diagram</summary>

<img src="docs/figures/albef-overview.svg" alt="ALBEF overview: a main model and a momentum model, each with image, text and fusion encoders, feeding the contrastive, masked-token and matching losses" width="862">

</details>

<details>
<summary>Detailed diagram</summary>

<img src="docs/figures/albef-all-in-one.svg" alt="The whole ALBEF pre-training step in one diagram, with the main model and the momentum model side by side" width="1120">

</details>

<details>
<summary>Code</summary>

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

</details>

[paper]: https://arxiv.org/abs/1706.03762
[bert-paper]: https://arxiv.org/abs/1810.04805
[gpt-paper]: https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
[clip-paper]: https://arxiv.org/abs/2103.00020
[albef-paper]: https://arxiv.org/abs/2107.07651
