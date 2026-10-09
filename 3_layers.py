# 3. Layers
def encoder_layer(X, p, hp):
    X = self_attention_sublayer(X, p, hp)
    X = feed_forward_sublayer(X, p, hp)
    return X

def encoder(X, params, hp):
    for p in params:
        X = encoder_layer(X, p, hp)
    return X
