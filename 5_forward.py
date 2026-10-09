# 5. Forward Pass
ids = rng.integers(0, hp["v"], size=hp["n"])
PE = positional_encoding(hp["n"], hp["d_model"], hp["PE_base"])

X = embed(ids, E, PE, hp)
X_enc = encoder(X, params, hp)

print(X_enc.shape)
