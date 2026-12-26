import numpy as np

rng = np.random.default_rng()

# 1. Dimensions & Parameters
hp = {
    "batch_size": 3,
    "steps": 3,
    "seq_len": 8,
    "image_size": 256,
    "patch_size": 16,
    "channels": 3,
    "d_vocab": 30522,
    "cls_id": 101,
    "sep_id": 102,
    "mask_id": 103,
    "d_model": 768,
    "d_e": 256,
    "h": 12,
    "N_image": 12,
    "N_text": 6,
    "N_fusion": 6,
    "max_positions": 512,
    "temperature": 0.07,
    "queue_size": 6,  # 65536 in the paper
    "momentum": 0.995,
    "alpha": 0.4,
    "P_mask": 0.15,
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

# Momentum model: a second set of weights that starts as a copy and never gets gradients.
# The temperature and the matching head have no momentum version.
w_m = {name: weight for name, weight in w.items() if name not in ("temperature", "W_itm", "b_itm")}

# Queue: the momentum model's image and text vectors from earlier batches, newest first.
# ALBEF starts with a queue full of random vectors; here it starts empty and fills up.
queue_i, queue_t = np.empty((0, hp["d_e"])), np.empty((0, hp["d_e"]))

# 2. Helpers
def softmax(x, axis=-1):
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_scores = np.exp(x_shifted)
    return exp_scores / exp_scores.sum(axis=axis, keepdims=True)

def log_softmax(x, axis):
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    return x_shifted - np.log(np.exp(x_shifted).sum(axis=axis, keepdims=True))

def cross_entropy(targets, logits, axis=-1):
    # With a one-hot target only one term survives, and this is the negative log likelihood.
    return -(targets * log_softmax(logits, axis)).sum(axis=axis).mean()

def dropout(x):
    if not hp["training"]:
        return x
    return x * rng.binomial(1, 1 - hp["P_drop"], x.shape) / (1 - hp["P_drop"])

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x * x * x)))

def soft_targets(one_hot, momentum_logits, axis=-1):
    # Mix the true label with what the momentum model predicts.
    # Training raises alpha from 0 to 0.4 over the first epoch.
    return (1 - hp["alpha"]) * one_hot + hp["alpha"] * softmax(momentum_logits, axis)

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
    return y_cls @ w["W_itm"] + w["b_itm"]

def masked_lm(y):
    y = gelu(y @ w["W_mlm"] + w["b_mlm"])
    y = layer_norm(y, "mlm")
    return y @ w["E"].T + w["b_vocab"]

def mask_tokens(captions):
    # Pick 15% of the tokens, never [CLS]. Of those, 80% become [MASK], 10% become a
    # random token and 10% stay as they are. The model has to predict all of them.
    masked = np.zeros(captions.shape, dtype=bool)
    while not masked.any():  # a batch this small can end up with none
        masked = (rng.random(captions.shape) < hp["P_mask"]) & (captions != hp["cls_id"])
    action = rng.random(captions.shape)
    random_tokens = rng.integers(0, hp["d_vocab"], captions.shape)
    masked_captions = np.where(masked & (action < 0.8), hp["mask_id"], captions)
    masked_captions = np.where(masked & (action >= 0.9), random_tokens, masked_captions)
    return masked_captions, masked

def sample_hard_negatives(similarities):
    # One wrong column per row. The more similar it is, the more likely it gets picked.
    weights = softmax(similarities)
    np.fill_diagonal(weights, 0)
    return [rng.choice(len(row), p=row / row.sum()) for row in weights]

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

def align(images, captions):
    z = np.stack([image_encoder(image) for image in images])
    y = np.stack([text_encoder(caption) for caption in captions])
    return z, y, image_projection(z[:, 0]), text_projection(y[:, 0])

def fuse(y, z):
    return np.stack([fusion_encoder(y_i, z_i) for y_i, z_i in zip(y, z)])

def predict_masked(masked_captions, masked, z):
    y = np.stack([text_encoder(caption) for caption in masked_captions])
    return masked_lm(fuse(y, z)[masked])

def momentum_model(forward, *inputs):
    # The same forward pass, run with the momentum weights.
    global w
    w_main, w = w, w_m
    outputs = forward(*inputs)
    w = w_main
    return outputs

def momentum_update():
    # An exponential moving average of the main weights. Backpropagation is left out here,
    # so the main weights never change and this has nothing to follow.
    for name in w_m:
        w_m[name] = hp["momentum"] * w_m[name] + (1 - hp["momentum"]) * w[name]

def update_queue(I_m, T_m):
    # Add this batch and drop the oldest.
    global queue_i, queue_t
    queue_i = np.concatenate([I_m, queue_i])[:hp["queue_size"]]
    queue_t = np.concatenate([T_m, queue_t])[:hp["queue_size"]]

def contrastive_loss(I_e, T_e, I_m, T_m):
    # Compare each main vector with the momentum vectors of this batch and of the queue.
    I_all, T_all = np.concatenate([I_m, queue_i]), np.concatenate([T_m, queue_t])
    logits_i = I_e @ T_all.T / w["temperature"]  # image -> text: a row per image
    logits_t = I_all @ T_e.T / w["temperature"]  # text -> image: a column per text

    # Pair i is the positive. The momentum model scores the same pairs to soften that.
    N, M = logits_i.shape
    targets_i = soft_targets(np.eye(N, M), I_m @ T_all.T / w["temperature"], axis=1)
    targets_t = soft_targets(np.eye(M, N), I_all @ T_m.T / w["temperature"], axis=0)
    loss = (cross_entropy(targets_i, logits_i, axis=1) + cross_entropy(targets_t, logits_t, axis=0)) / 2
    return loss, logits_i[:, :N], logits_t[:N]

def matching_loss(y, z, similarities_i, similarities_t):
    # Each right pair, each caption with a wrong image, and each image with a wrong caption.
    N = len(y)
    wrong_texts = sample_hard_negatives(similarities_i)
    wrong_images = sample_hard_negatives(similarities_t.T)
    y_pairs = np.concatenate([y, y, y[wrong_texts]])
    z_pairs = np.concatenate([z, z[wrong_images], z])
    labels = np.array([1] * N + [0] * 2 * N)
    logits = image_text_matching(fuse(y_pairs, z_pairs)[:, 0])
    return cross_entropy(np.eye(2)[labels], logits)

def masked_lm_loss(captions, z, z_m):
    masked_captions, masked = mask_tokens(captions)
    logits = predict_masked(masked_captions, masked, z)
    logits_m = momentum_model(predict_masked, masked_captions, masked, z_m)
    one_hot = np.zeros(logits.shape)
    one_hot[np.arange(len(logits)), captions[masked]] = 1
    return cross_entropy(soft_targets(one_hot, logits_m), logits)

def albef(images, captions):
    z, y, I_e, T_e = align(images, captions)
    momentum_update()
    z_m, _, I_m, T_m = momentum_model(align, images, captions)

    loss_itc, similarities_i, similarities_t = contrastive_loss(I_e, T_e, I_m, T_m)
    update_queue(I_m, T_m)
    loss_itm = matching_loss(y, z, similarities_i, similarities_t)
    loss_mlm = masked_lm_loss(captions, z, z_m)
    return loss_itc, loss_itm, loss_mlm

# 4. Forward Pass
# A few random batches, so that the queue fills up and starts dropping vectors.
for step in range(hp["steps"]):
    images = rng.normal(size=(hp["batch_size"], hp["channels"], hp["image_size"], hp["image_size"]))
    captions = rng.integers(1000, hp["d_vocab"], size=(hp["batch_size"], hp["seq_len"]))
    captions[:, 0], captions[:, -1] = hp["cls_id"], hp["sep_id"]

    loss_itc, loss_itm, loss_mlm = albef(images, captions)
    loss = loss_itc + loss_itm + loss_mlm
    print(loss_itc, loss_itm, loss_mlm, loss, len(queue_i))
