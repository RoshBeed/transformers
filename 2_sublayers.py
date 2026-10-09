# 2. Sublayers
def add_and_norm(X, sublayer_output, hp):
    X_residual = X + dropout(sublayer_output, hp["P_drop"], hp["training"])
    return layer_norm(X_residual, hp["eps"])

def self_attention_sublayer(X, p, hp, mask=None):
    h, d_k = hp["h"], hp["d_k"]
    Q, K, V = np.split(X @ p["W_QKV"], np.cumsum([h * d_k, h * d_k]), axis=-1)
    attention = multi_head_attention(Q, K, V, h, d_k, p["W_O"], mask)
    return add_and_norm(X, attention, hp)

def feed_forward_sublayer(X, p, hp):
    projected = feed_forward(X, p["W_1"], p["b_1"], p["W_2"], p["b_2"])
    return add_and_norm(X, projected, hp)
