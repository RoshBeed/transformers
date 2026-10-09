# 4. Dimensions & Parameters
hp = {"n": 8, "v": 32, "d_model": 64, "h": 8, "N": 6, "P_drop": 0.1, "PE_base": 10000, "eps": 1e-6,
      "training": False}
hp.update(d_k=hp["d_model"] // hp["h"], d_v=hp["d_model"] // hp["h"], d_ff=4 * hp["d_model"])

def init_layer_params(hp):
    d_model, d_ff, h, d_k, d_v = (hp[k] for k in ("d_model", "d_ff", "h", "d_k", "d_v"))
    return {"W_QKV": init_weight(d_model, h * (d_k + d_k + d_v)),
            "W_O":   init_weight(h * d_v, d_model),
            "W_1":   init_weight(d_model, d_ff), "b_1": np.zeros(d_ff),
            "W_2":   init_weight(d_ff, d_model), "b_2": np.zeros(d_model)}

E = init_weight(hp["v"], hp["d_model"])
params = [init_layer_params(hp) for _ in range(hp["N"])]
