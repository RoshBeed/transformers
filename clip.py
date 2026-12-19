import numpy as np

rng = np.random.default_rng()

# 1. Dimensions & Parameters
# Random vectors stand in for the pooled ViT-B/32 and text encoder outputs.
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
w["t"] = np.log(1 / hp["temperature"])

# 2. Helpers
def log_softmax(x, axis):
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    return x_shifted - np.log(np.exp(x_shifted).sum(axis=axis, keepdims=True))

def softmax(x):
    return np.exp(log_softmax(x, axis=-1))

def l2_normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def image_projection(image_features):
    return l2_normalize(image_features @ w["W_i"])

def text_projection(text_features):
    return l2_normalize(text_features @ w["W_t"])

def logit_scale():
    return min(np.exp(w["t"]), hp["max_logit_scale"])

# 3. Layers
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
image_features = rng.normal(size=(hp["N"], hp["d_image"]))
text_features = rng.normal(size=(hp["N"], hp["d_text"]))

logits = clip(image_features, text_features)
loss = clip_loss(logits)

# Zero-shot inference for one image and three classes with two prompts each.
prompt_features = rng.normal(size=(3, 2, hp["d_text"]))
classifier = zero_shot_classifier(prompt_features)
output_probabilities = classify(image_features[:1], classifier)

print(logits.shape, loss)
print(output_probabilities.shape)
