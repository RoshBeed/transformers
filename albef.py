import numpy as np

rng = np.random.default_rng()

# 1. Dimensions & Parameters
hp = {
    "batch_size": 2,
    "image_size": 256,
    "patch_size": 16,
    "channels": 3,
    "d_vocab": 30522,
    "d_model": 768,
    "d_e": 256,
    "h": 12,
    "N_image": 12,
    "N_text": 6,
    "N_fusion": 6,
    "max_positions": 512,
    "temperature": 0.07,
    "P_drop": 0.1,
    "eps_image": 1e-06,
    "eps_text": 1e-12,
    "training": False,
}
assert hp["d_model"] % hp["h"] == 0
assert hp["image_size"] % hp["patch_size"] == 0
hp["d_k"] = hp["d_v"] = hp["d_model"] // hp["h"]
hp["d_ff"] = 4 * hp["d_model"]
hp["n_patches"] = (hp["image_size"] // hp["patch_size"]) ** 2
hp["d_patch"] = hp["channels"] * hp["patch_size"] ** 2

def init_weight(*shape):
    return rng.normal(0, 0.02, shape)

def init_multi_head_attention(sublayer, N):
    for name, d in (("Q", hp["d_k"]), ("K", hp["d_k"]), ("V", hp["d_v"])):
        w[f"W_{name}_{sublayer}"] = init_weight(N, hp["h"], hp["d_model"], d)
        w[f"b_{name}_{sublayer}"] = np.zeros((N, hp["h"], d))
    w[f"W_O_{sublayer}"] = init_weight(N, hp["h"] * hp["d_v"], hp["d_model"])
    w[f"b_O_{sublayer}"] = np.zeros((N, hp["d_model"]))

def init_feed_forward_network(stack, N):
    w[f"W_1_{stack}"], w[f"b_1_{stack}"] = init_weight(N, hp["d_model"], hp["d_ff"]), np.zeros((N, hp["d_ff"]))
    w[f"W_2_{stack}"], w[f"b_2_{stack}"] = init_weight(N, hp["d_ff"], hp["d_model"]), np.zeros((N, hp["d_model"]))

def init_layer_norm(sublayer, *N):
    w[f"gain_{sublayer}"], w[f"bias_{sublayer}"] = np.ones((*N, hp["d_model"])), np.zeros((*N, hp["d_model"]))

w = {}
# Image encoder: a ViT, with one extra position for [CLS].
w["W_patch"], w["b_patch"] = init_weight(hp["d_patch"], hp["d_model"]), np.zeros(hp["d_model"])
w["cls_image"] = init_weight(1, hp["d_model"])
w["E_position_image"] = init_weight(hp["n_patches"] + 1, hp["d_model"])
init_layer_norm("self_image", hp["N_image"])
init_multi_head_attention("self_image", hp["N_image"])
init_layer_norm("ffn_image", hp["N_image"])
init_feed_forward_network("image", hp["N_image"])
init_layer_norm("image")

# Text encoder: the first six layers of BERT.
w["E"] = init_weight(hp["d_vocab"], hp["d_model"])
w["E_position"] = init_weight(hp["max_positions"], hp["d_model"])
w["E_segment"] = init_weight(2, hp["d_model"])
init_layer_norm("embed")
init_multi_head_attention("self_text", hp["N_text"])
init_layer_norm("self_text", hp["N_text"])
init_feed_forward_network("text", hp["N_text"])
init_layer_norm("ffn_text", hp["N_text"])

# Fusion encoder: the last six layers of BERT, plus cross-attention.
init_multi_head_attention("self_fusion", hp["N_fusion"])
init_layer_norm("self_fusion", hp["N_fusion"])
init_multi_head_attention("cross_fusion", hp["N_fusion"])
init_layer_norm("cross_fusion", hp["N_fusion"])
init_feed_forward_network("fusion", hp["N_fusion"])
init_layer_norm("ffn_fusion", hp["N_fusion"])

# Heads
w["W_i"], w["b_i"] = init_weight(hp["d_model"], hp["d_e"]), np.zeros(hp["d_e"])
w["W_t"], w["b_t"] = init_weight(hp["d_model"], hp["d_e"]), np.zeros(hp["d_e"])
w["temperature"] = hp["temperature"]
w["W_itm"], w["b_itm"] = init_weight(hp["d_model"], 2), np.zeros(2)
w["W_mlm"], w["b_mlm"] = init_weight(hp["d_model"], hp["d_model"]), np.zeros(hp["d_model"])
init_layer_norm("mlm")
w["b_vocab"] = np.zeros(hp["d_vocab"])

# 2. Helpers
def softmax(x):
    x_shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_scores = np.exp(x_shifted)
    return exp_scores / exp_scores.sum(axis=-1, keepdims=True)

def dropout(x):
    if not hp["training"]:
        return x
    return x * rng.binomial(1, 1 - hp["P_drop"], x.shape) / (1 - hp["P_drop"])

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

def l2_normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def layer_norm(x, sublayer, layer=None, eps=hp["eps_text"]):
    gain, bias = w[f"gain_{sublayer}"], w[f"bias_{sublayer}"]
    if layer is not None:
        gain, bias = gain[layer], bias[layer]
    mean = x.mean(axis=-1, keepdims=True)
    variance = x.var(axis=-1, keepdims=True)
    x_norm = (x - mean) / np.sqrt(variance + eps)
    return gain * x_norm + bias

def scaled_dot_product_attention(Q, K, V, sublayer):
    scores = (Q @ K.T) / np.sqrt(hp["d_k"])
    weights = softmax(scores)
    # ALBEF uses dropout in BERT's layers but not in the ViT.
    if sublayer != "self_image":
        weights = dropout(weights)
    return weights @ V

def multi_head_attention(Q, K, V, layer, sublayer):
    heads = []
    for head in range(hp["h"]):
        Q_head = Q @ w[f"W_Q_{sublayer}"][layer, head] + w[f"b_Q_{sublayer}"][layer, head]
        K_head = K @ w[f"W_K_{sublayer}"][layer, head] + w[f"b_K_{sublayer}"][layer, head]
        V_head = V @ w[f"W_V_{sublayer}"][layer, head] + w[f"b_V_{sublayer}"][layer, head]
        heads.append(scaled_dot_product_attention(Q_head, K_head, V_head, sublayer))
    return np.concatenate(heads, axis=-1) @ w[f"W_O_{sublayer}"][layer] + w[f"b_O_{sublayer}"][layer]

def feed_forward_network(x, layer, stack):
    hidden = gelu(x @ w[f"W_1_{stack}"][layer] + w[f"b_1_{stack}"][layer])
    return hidden @ w[f"W_2_{stack}"][layer] + w[f"b_2_{stack}"][layer]

def add_and_norm(x, sublayer_output, layer, sublayer):
    x_residual = x + sublayer_output
    return layer_norm(x_residual, sublayer, layer)

def patches(image):
    # (3, 256, 256) -> (256, 768): a 16 x 16 grid of flattened 3 x 16 x 16 patches.
    p, grid = hp["patch_size"], hp["image_size"] // hp["patch_size"]
    x = image.reshape(hp["channels"], grid, p, grid, p)
    return x.transpose(1, 3, 0, 2, 4).reshape(hp["n_patches"], hp["d_patch"])

def patch_embedding(image):
    x = patches(image) @ w["W_patch"] + w["b_patch"]
    return np.concatenate([w["cls_image"], x])

def text_embedding(tokens):
    # A caption is a single sentence, so every token is in segment 0.
    return w["E"][tokens] + w["E_position"][:len(tokens)] + w["E_segment"][0]

def image_projection(z_cls):
    return l2_normalize(z_cls @ w["W_i"] + w["b_i"])

def text_projection(y_cls):
    return l2_normalize(y_cls @ w["W_t"] + w["b_t"])

def image_text_matching(y_cls):
    return softmax(y_cls @ w["W_itm"] + w["b_itm"])

def masked_lm(y):
    y = gelu(y @ w["W_mlm"] + w["b_mlm"])
    y = layer_norm(y, "mlm")
    return softmax(y @ w["E"].T + w["b_vocab"])

# 3. Layers
def image_encoder_layer(x, layer):
    # ViT normalises before each sublayer; BERT normalises after.
    residual = x
    x = layer_norm(x, "self_image", layer, hp["eps_image"])
    x = residual + multi_head_attention(x, x, x, layer, "self_image")

    residual = x
    x = layer_norm(x, "ffn_image", layer, hp["eps_image"])
    x = residual + feed_forward_network(x, layer, "image")
    return x

def text_encoder_layer(y, layer):
    residual = y
    y = multi_head_attention(y, y, y, layer, "self_text")
    y = dropout(y)
    y = add_and_norm(residual, y, layer, "self_text")

    residual = y
    y = feed_forward_network(y, layer, "text")
    y = dropout(y)
    y = add_and_norm(residual, y, layer, "ffn_text")
    return y

def fusion_encoder_layer(y, z, layer):
    residual = y
    y = multi_head_attention(y, y, y, layer, "self_fusion")
    y = dropout(y)
    y = add_and_norm(residual, y, layer, "self_fusion")

    # Each word queries the image patches.
    residual = y
    y = multi_head_attention(y, z, z, layer, "cross_fusion")
    y = dropout(y)
    y = add_and_norm(residual, y, layer, "cross_fusion")

    residual = y
    y = feed_forward_network(y, layer, "fusion")
    y = dropout(y)
    y = add_and_norm(residual, y, layer, "ffn_fusion")
    return y

def image_encoder(image):
    x = patch_embedding(image) + w["E_position_image"]
    for layer in range(hp["N_image"]):
        x = image_encoder_layer(x, layer)
    return layer_norm(x, "image", eps=hp["eps_image"])

def text_encoder(tokens):
    y = layer_norm(text_embedding(tokens), "embed")
    y = dropout(y)
    for layer in range(hp["N_text"]):
        y = text_encoder_layer(y, layer)
    return y

def fusion_encoder(y, z):
    for layer in range(hp["N_fusion"]):
        y = fusion_encoder_layer(y, z, layer)
    return y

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

# 4. Forward Pass
images = rng.normal(size=(hp["batch_size"], hp["channels"], hp["image_size"], hp["image_size"]))
# [CLS] a dog chasing a man [SEP] and [CLS] a man chasing a dog [SEP]; 103 is [MASK].
captions = np.array([[101, 1037, 3899, 11777, 1037, 2158, 102],
                     [101, 1037, 2158, 11777, 1037, 3899, 102]])
masked_positions = np.array([3])
masked_captions = captions.copy()
masked_captions[:, masked_positions] = 103

similarities, match_probabilities, masked_probabilities = albef(
    images, captions, masked_captions, masked_positions)

print(similarities.shape, match_probabilities.shape, masked_probabilities.shape)
