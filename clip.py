import numpy as np

rng = np.random.default_rng()

# 1. Dimensions & Parameters
hp = {"N": 8, "d_image": 768, "d_text": 512, "d_e": 512,
      "temperature": 0.07, "max_logit_scale": 100}

w = {
    "W_i": rng.normal(0, 0.02, (hp["d_image"], hp["d_e"])),
    "W_t": rng.normal(0, 0.02, (hp["d_text"], hp["d_e"])),
    "t": np.log(1 / hp["temperature"]),
}

# 2. Helpers
def l2_normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def log_softmax(x, axis=-1):
    return x - np.logaddexp.reduce(x, axis=axis, keepdims=True)

def softmax(x):
    return np.exp(log_softmax(x))

def text_projection(text_features):
    return l2_normalize(text_features @ w["W_t"])

# 3. Layers
def similarity(image_features, classifier):
    images = l2_normalize(image_features @ w["W_i"])
    scale = min(np.exp(w["t"]), hp["max_logit_scale"])
    return images @ classifier * scale

def clip(image_features, text_features):
    return similarity(image_features, text_projection(text_features).T)

def clip_loss(logits):
    if logits.shape[0] != logits.shape[1]:
        raise ValueError("Contrastive loss requires a square matrix of paired examples")
    # Matching pairs lie on the diagonal in both directions.
    loss_i = -log_softmax(logits, axis=1).diagonal().mean()
    loss_t = -log_softmax(logits, axis=0).diagonal().mean()
    return (loss_i + loss_t) / 2

def zero_shot_classifier(prompt_features):
    return l2_normalize(text_projection(prompt_features).mean(axis=1)).T

def classify(image_features, classifier):
    return softmax(similarity(image_features, classifier))

# 4. Forward Pass
# Dummy pooled encoder outputs for eight image-text pairs.
image_features = rng.normal(size=(hp["N"], hp["d_image"]))
text_features = rng.normal(size=(hp["N"], hp["d_text"]))
logits = clip(image_features, text_features)
loss = clip_loss(logits)
print(logits.shape, loss)

# One image, three classes, two prompts per class.
prompt_features = rng.normal(size=(3, 2, hp["d_text"]))
classifier = zero_shot_classifier(prompt_features)
output_probabilities = classify(image_features[:1], classifier)
print(output_probabilities.shape)
