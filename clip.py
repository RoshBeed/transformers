import numpy as np

rng = np.random.default_rng()

# 1. Dimensions & Parameters
# CLIP ViT-B/32. The two encoders have separate weights and share a head width.
hp = {
    "N": 8,  # number of paired examples
    "image_size": 224,
    "patch_size": 32,
    "d_image": 768,
    "d_text": 512,
    "d_e": 512,
    "layers": 12,
    "d_k": 64,
    "d_vocab": 49408,
    "max_positions": 77,
    "eps": 1e-05,
    "temperature": 0.07,
    "max_logit_scale": 100,
}
hp["patches"] = (hp["image_size"] // hp["patch_size"]) ** 2

def init_weight(*shape):
    return rng.normal(0, 0.02, shape)

def init_layer_norm(d_model):
    return np.ones(d_model), np.zeros(d_model)

def init_transformer(d_model):
    weights = {}
    for layer in range(hp["layers"]):
        for name in ("Q", "K", "V", "O"):
            weights["W_" + name, layer] = init_weight(d_model, d_model)
            weights["b_" + name, layer] = np.zeros(d_model)
        weights["W_1", layer] = init_weight(d_model, 4 * d_model)
        weights["b_1", layer] = np.zeros(4 * d_model)
        weights["W_2", layer] = init_weight(4 * d_model, d_model)
        weights["b_2", layer] = np.zeros(d_model)
        weights["self", layer] = init_layer_norm(d_model)
        weights["ffn", layer] = init_layer_norm(d_model)
    return weights

w = {}
w["W_patch"] = init_weight(3 * hp["patch_size"] ** 2, hp["d_image"])
w["CLS"] = init_weight(1, hp["d_image"])
w["image_position"] = init_weight(hp["patches"] + 1, hp["d_image"])
w["pre"] = init_layer_norm(hp["d_image"])
w["vision"] = init_transformer(hp["d_image"])
w["post"] = init_layer_norm(hp["d_image"])

w["E"] = init_weight(hp["d_vocab"], hp["d_text"])
w["text_position"] = init_weight(hp["max_positions"], hp["d_text"])
w["text"] = init_transformer(hp["d_text"])
w["final"] = init_layer_norm(hp["d_text"])

w["W_i"] = init_weight(hp["d_image"], hp["d_e"])
w["W_t"] = init_weight(hp["d_text"], hp["d_e"])
w["t"] = np.log(1 / hp["temperature"])

# 2. Helpers
def log_softmax(x, axis):
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    return x_shifted - np.log(np.exp(x_shifted).sum(axis=axis, keepdims=True))

def softmax(x):
    return np.exp(log_softmax(x, axis=-1))

def l2_normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def layer_norm(x, parameters):
    gain, bias = parameters
    mean = x.mean(axis=-1, keepdims=True)
    variance = x.var(axis=-1, keepdims=True)
    return gain * (x - mean) / np.sqrt(variance + hp["eps"]) + bias

def quick_gelu(x):
    return x / (1 + np.exp(-1.702 * x))

def scaled_dot_product_attention(Q, K, V, mask):
    scores = (Q @ K.swapaxes(-1, -2)) / np.sqrt(hp["d_k"])
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    return softmax(scores) @ V

def split_heads(x):
    batch, length, width = x.shape
    return x.reshape(batch, length, width // hp["d_k"], hp["d_k"]).swapaxes(1, 2)

def multi_head_attention(x, weights, layer, mask):
    Q = split_heads(x @ weights["W_Q", layer] + weights["b_Q", layer])
    K = split_heads(x @ weights["W_K", layer] + weights["b_K", layer])
    V = split_heads(x @ weights["W_V", layer] + weights["b_V", layer])
    heads = scaled_dot_product_attention(Q, K, V, mask)
    return heads.swapaxes(1, 2).reshape(x.shape) @ weights["W_O", layer] + weights["b_O", layer]

def feed_forward_network(x, weights, layer):
    hidden = quick_gelu(x @ weights["W_1", layer] + weights["b_1", layer])
    return hidden @ weights["W_2", layer] + weights["b_2", layer]

def image_projection(image_features):
    return l2_normalize(image_features @ w["W_i"])

def text_projection(text_features):
    return l2_normalize(text_features @ w["W_t"])

def logit_scale():
    return min(np.exp(w["t"]), hp["max_logit_scale"])

# 3. Layers
def transformer(x, weights, mask=None):
    for layer in range(hp["layers"]):
        y = layer_norm(x, weights["self", layer])
        x = x + multi_head_attention(y, weights, layer, mask)
        y = layer_norm(x, weights["ffn", layer])
        x = x + feed_forward_network(y, weights, layer)
    return x

def image_encoder(images):
    # Preprocessed RGB images: (batch, 224, 224, 3) -> 49 patches plus CLS.
    p = hp["patch_size"]
    grid = hp["image_size"] // p
    patches = images.reshape(len(images), grid, p, grid, p, 3)
    patches = patches.swapaxes(2, 3).reshape(len(images), hp["patches"], 3 * p * p)
    x = patches @ w["W_patch"]
    cls = np.broadcast_to(w["CLS"], (len(images), 1, hp["d_image"]))
    x = np.concatenate([cls, x], axis=1) + w["image_position"]
    x = transformer(layer_norm(x, w["pre"]), w["vision"])
    return layer_norm(x[:, 0], w["post"])

def text_encoder(tokens):
    # In CLIP's vocabulary the end-of-text token has the highest ID.
    length = tokens.shape[1]
    x = w["E"][tokens] + w["text_position"][:length]
    mask = np.tril(np.ones((length, length), dtype=bool))
    x = transformer(x, w["text"], mask)
    eot = tokens.argmax(axis=1)
    return layer_norm(x[np.arange(len(tokens)), eot], w["final"])

def clip(image_features, text_features):
    I_e = image_projection(image_features)
    T_e = text_projection(text_features)
    return I_e @ T_e.T * logit_scale()

def clip_loss(logits):
    # Row i and column i form a matching image-text pair.
    if logits.shape[0] != logits.shape[1]:
        raise ValueError("Contrastive loss requires a square matrix of paired examples")
    labels = np.arange(len(logits))
    loss_i = -log_softmax(logits, axis=1)[labels, labels].mean()
    loss_t = -log_softmax(logits, axis=0)[labels, labels].mean()
    return (loss_i + loss_t) / 2

def zero_shot_classifier(prompt_features):
    # (classes, prompts per class, d_text) -> (d_e, classes)
    embeddings = text_projection(prompt_features)
    return l2_normalize(embeddings.mean(axis=1)).T

def classify(image_features, classifier):
    logits = image_projection(image_features) @ classifier * logit_scale()
    return softmax(logits)

# 4. Forward Pass
# Synthetic images and token IDs stand in for preprocessed data.
images = rng.normal(size=(hp["N"], hp["image_size"], hp["image_size"], 3))
tokens = rng.integers(0, hp["d_vocab"] - 2, size=(hp["N"], 8))
tokens[:, 0], tokens[:, -1] = 49406, 49407  # start and end of text

image_features = image_encoder(images)
text_features = text_encoder(tokens)
logits = clip(image_features, text_features)
loss = clip_loss(logits)

# Three classes with two prompt templates each. Cache the classifier once.
prompts = rng.integers(0, hp["d_vocab"] - 2, size=(3, 2, 8))
prompts[:, :, 0], prompts[:, :, -1] = 49406, 49407
prompt_features = text_encoder(prompts.reshape(6, 8)).reshape(3, 2, hp["d_text"])
classifier = zero_shot_classifier(prompt_features)
output_probabilities = classify(image_features[:1], classifier)

print(logits.shape, loss)
print(output_probabilities.shape)
