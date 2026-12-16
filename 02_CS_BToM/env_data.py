import numpy as np
from embodied_shared.core import normal
from embodied_shared.data import features, conflicts


def build(seed, split, hard, params):
    _, speech, y, g = features("full", split)
    _, action, _, gg = features("trace", split)
    _, joint, _, jg = features("joint_conflict" if hard else "joint", split)
    assert np.array_equal(g, gg) and np.array_equal(g, jg)
    train = features("full", "train")[2]
    prior = normal(np.bincount(train, minlength=7) + 1.0)
    if hard:
        speech = speech[conflicts([(None, None, t) for t in y])]
    # Resample paired episodes with replacement within the fixed partition.
    idx = np.random.default_rng(seed).integers(len(y), size=len(y))
    u, v, j = [normal(x[idx, :7]) for x in (speech, action, joint)]
    return dict(u=u, v=v, j=j, y=y[idx], prior=prior)


def evaluate(d, posterior, rerank=False, penalty=0.0):
    intent = posterior.argmax(1)
    spoken = d["u"].argmax(1)
    actions = np.arange(7)[None, :]
    rejection = (actions != spoken[:, None]) * (1 - 0.7 * posterior)
    action = (posterior - penalty * rejection).argmax(1) if rerank else intent
    actual = (action != spoken) * (1 - 0.7 * (action == d["y"]))
    return dict(
        conflict_accuracy=(intent == d["y"]).mean(),
        efficiency=((action == d["y"]) * (1 - actual)).mean(),
        rejection=actual.mean(),
    )
