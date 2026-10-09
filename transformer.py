import numpy as np

rng = np.random.default_rng()

# 1. Dimensions & Parameters
n = 8
v = 32
d_model = 64
h = 8
N = 6
assert d_model % h == 0
d_k = d_v = d_model // h
d_ff = 4 * d_model
P_drop = 0.1
PE_base = 10000
eps = 1e-6
training = False

def init_weight(*shape):
    return rng.normal(0, shape[-2] ** -0.5, shape)

def init_attention():
    return (init_weight(N, h, d_model, d_k), init_weight(N, h, d_model, d_k),
            init_weight(N, h, d_model, d_v), init_weight(N, h * d_v, d_model))

def init_feed_forward():
    return (init_weight(N, d_model, d_ff), np.zeros((N, d_ff)),
            init_weight(N, d_ff, d_model), np.zeros((N, d_model)))

def init_add_and_norm():
    return np.ones((N, d_model)), np.zeros((N, d_model))

E = init_weight(v, d_model)

W_Q_self_enc, W_K_self_enc, W_V_self_enc, W_O_self_enc = init_attention()
gain_self_enc, bias_self_enc = init_add_and_norm()
W_1_enc, b_1_enc, W_2_enc, b_2_enc = init_feed_forward()
gain_ff_enc, bias_ff_enc = init_add_and_norm()

W_Q_self_dec, W_K_self_dec, W_V_self_dec, W_O_self_dec = init_attention()
gain_self_dec, bias_self_dec = init_add_and_norm()
W_Q_cross, W_K_cross, W_V_cross, W_O_cross = init_attention()
gain_cross, bias_cross = init_add_and_norm()
W_1_dec, b_1_dec, W_2_dec, b_2_dec = init_feed_forward()
gain_ff_dec, bias_ff_dec = init_add_and_norm()

# 2. Helpers
def softmax(x, axis=-1):
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    return np.exp(x_shifted) / np.sum(np.exp(x_shifted), axis=axis, keepdims=True)

def dropout(X):
    if not training:
        return X
    return X * rng.binomial(1, 1 - P_drop, X.shape) / (1 - P_drop)

def layer_norm(X, gain, bias):
    X_norm = (X - X.mean(-1, keepdims=True)) / (X.std(-1, keepdims=True) + eps)
    return gain * X_norm + bias

def subsequent_mask(n):
    return np.tril(np.ones((n, n), dtype=bool))

def positional_encoding(n):
    pos, i = np.arange(n)[:, None], np.arange(d_model // 2)[None, :]
    angle = pos / PE_base ** (2 * i / d_model)
    PE = np.empty((n, d_model))
    PE[:, 0::2], PE[:, 1::2] = np.sin(angle), np.cos(angle)
    return PE

def scaled_dot_product_attention(Q, K, V, mask=None):
    scores = (Q @ K.T) / np.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    return softmax(scores) @ V

def multi_head_attention(Q, K, V, W_Q, W_K, W_V, W_O, mask=None):
    heads = [scaled_dot_product_attention(Q @ W_Q_i, K @ W_K_i, V @ W_V_i, mask)
             for W_Q_i, W_K_i, W_V_i in zip(W_Q, W_K, W_V)]
    return np.concatenate(heads, axis=-1) @ W_O

def feed_forward(X, W_1, b_1, W_2, b_2):
    return np.maximum(0, X @ W_1 + b_1) @ W_2 + b_2

def add_and_norm(X, sublayer_output, gain, bias):
    X_residual = X + sublayer_output
    return layer_norm(X_residual, gain, bias)

def embed(ids):
    return E[ids] * np.sqrt(d_model)

def output_probabilities(X):
    logits = X @ E.T
    return softmax(logits)

# 3. Layers
def encoder_layer(X, W_Q_self, W_K_self, W_V_self, W_O_self, gain_self, bias_self,
                  W_1, b_1, W_2, b_2, gain_ff, bias_ff):
    attention = multi_head_attention(X, X, X, W_Q_self, W_K_self, W_V_self, W_O_self)
    attention = dropout(attention)
    X = add_and_norm(X, attention, gain_self, bias_self)
    projected = feed_forward(X, W_1, b_1, W_2, b_2)
    projected = dropout(projected)
    X = add_and_norm(X, projected, gain_ff, bias_ff)
    return X

def decoder_layer(X, z, W_Q_self, W_K_self, W_V_self, W_O_self, gain_self, bias_self,
                  W_Q_cr, W_K_cr, W_V_cr, W_O_cr, gain_cr, bias_cr,
                  W_1, b_1, W_2, b_2, gain_ff, bias_ff):
    attention = multi_head_attention(X, X, X, W_Q_self, W_K_self, W_V_self, W_O_self,
                                     subsequent_mask(len(X)))
    attention = dropout(attention)
    X = add_and_norm(X, attention, gain_self, bias_self)
    cross_attention = multi_head_attention(X, z, z, W_Q_cr, W_K_cr, W_V_cr, W_O_cr)
    cross_attention = dropout(cross_attention)
    X = add_and_norm(X, cross_attention, gain_cr, bias_cr)
    projected = feed_forward(X, W_1, b_1, W_2, b_2)
    projected = dropout(projected)
    X = add_and_norm(X, projected, gain_ff, bias_ff)
    return X

def encoder(X):
    for l in range(N):
        X = encoder_layer(X, W_Q_self_enc[l], W_K_self_enc[l], W_V_self_enc[l], W_O_self_enc[l],
                          gain_self_enc[l], bias_self_enc[l],
                          W_1_enc[l], b_1_enc[l], W_2_enc[l], b_2_enc[l],
                          gain_ff_enc[l], bias_ff_enc[l])
    return X

def decoder(X, z):
    for l in range(N):
        X = decoder_layer(X, z, W_Q_self_dec[l], W_K_self_dec[l], W_V_self_dec[l], W_O_self_dec[l],
                          gain_self_dec[l], bias_self_dec[l],
                          W_Q_cross[l], W_K_cross[l], W_V_cross[l], W_O_cross[l],
                          gain_cross[l], bias_cross[l],
                          W_1_dec[l], b_1_dec[l], W_2_dec[l], b_2_dec[l],
                          gain_ff_dec[l], bias_ff_dec[l])
    return X

# 4. Forward Pass
ids, ids_target = rng.integers(0, v, size=n), rng.integers(0, v, size=n)
PE = positional_encoding(n)

X = embed(ids) + PE
X = dropout(X)
z = encoder(X)

Y = embed(ids_target) + PE
Y = dropout(Y)
Y_dec = decoder(Y, z)
probabilities = output_probabilities(Y_dec)

print(z.shape, Y_dec.shape, probabilities.shape)
