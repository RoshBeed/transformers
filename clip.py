import numpy as np

rng = np.random.default_rng()

# 1. Dimensions & Parameters
# Widths follow ViT-B/32. The image and text encoders (a ViT and a Transformer)
# are stand-ins here: the inputs are already their pooled output features.
hp = {
    "N": 8,
    "d_image": 768,
    "d_text": 512,
    "d_e": 512,
    "temperature": 0.07,
    "max_logit_scale": 100,
}

def init_weight(*shape):
    return rng.normal(0, 0.02, shape)

w = {}
w["W_i"] = init_weight(hp["d_image"], hp["d_e"])
w["W_t"] = init_weight(hp["d_text"], hp["d_e"])
# The temperature is learned as a log-parameterised multiplicative scale.
w["t"] = np.log(1 / hp["temperature"])

# 2. Helpers
def log_softmax(x, axis):
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    return x_shifted - np.log(np.exp(x_shifted).sum(axis=axis, keepdims=True))

def l2_normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def image_projection(image_features):
    return l2_normalize(image_features @ w["W_i"])

def text_projection(text_features):
    return l2_normalize(text_features @ w["W_t"])

def logit_scale():
    return min(np.exp(w["t"]), hp["max_logit_scale"])

# 3. Model
def clip(image_features, text_features):
    I_e = image_projection(image_features)
    T_e = text_projection(text_features)
    return I_e @ T_e.T * logit_scale()

def clip_loss(logits):
    # Pair i is the positive for row i and column i; all others are negatives.
    labels = np.arange(len(logits))
    loss_i = -log_softmax(logits, axis=1)[labels, labels].mean()  # image -> text
    loss_t = -log_softmax(logits, axis=0)[labels, labels].mean()  # text -> image
    return (loss_i + loss_t) / 2

# 4. Forward Pass
image_features = rng.normal(size=(hp["N"], hp["d_image"]))
text_features = rng.normal(size=(hp["N"], hp["d_text"]))

logits = clip(image_features, text_features)
loss = clip_loss(logits)

print(logits.shape, loss)
