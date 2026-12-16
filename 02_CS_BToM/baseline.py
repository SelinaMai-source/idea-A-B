from embodied_shared.core import normal
from .env_data import evaluate


def run(name, d, c):
    if name == "Pure-VLM-CoT":
        post = d["j"]
    elif name == "BIP-ALM":
        # Goal prior and Boltzmann inverse planning over observed action traces.
        post = normal(d["prior"] * d["v"] ** 0.7 * d["u"])
    elif name == "Naive-Fusion":
        post = (d["u"] + d["v"]) / 2
    else:
        raise KeyError(name)
    return evaluate(d, post)
