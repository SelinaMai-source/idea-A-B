"""Observed-group Bradley-Terry rewards for MaxMin PPO and a generation diagnostic."""

import joblib
import numpy as np
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .core import RUN
from .cost import dump
from .pairs import prism
from .protocol import training_rows


def features(prompt, answer):
    # Explicitly separate the response and words shared with the question.
    overlap = sorted(set(prompt.lower().split()) & set(answer.lower().split()))
    return answer + " " + " ".join("shared_" + x for x in overlap)


def rewards(phase):
    file = RUN / f"reward-{phase}.joblib"
    if not file.is_file():
        ids = {x["uid"] for x in training_rows(phase) if x["group"] < 4}
        pairs = [r for r in prism("train") if r["uid"] in ids]
        vec = TfidfVectorizer(
            max_features=60000, min_df=2, ngram_range=(1, 2), sublinear_tf=True
        )
        vec.fit(
            [features(r["prompt"], r[k]) for r in pairs for k in ("chosen", "rejected")]
        )
        models = []
        for group in range(4):
            rows = [r for r in pairs if r["group"] == group]
            a, b = [
                vec.transform([features(r["prompt"], r[key]) for r in rows])
                for key in ("chosen", "rejected")
            ]
            x = vstack((a - b, b - a))
            y = np.repeat([1, 0], len(rows))
            weight = np.tile([r["high"] - r["low"] for r in rows], 2)
            model = LogisticRegression(
                C=5.0, fit_intercept=False, max_iter=250, random_state=42
            )
            models.append(model.fit(x, y, sample_weight=weight))
        dump(file, (vec, models))
    return joblib.load(file)


def values(model, prompts, answers):
    vec, models = model
    x = vec.transform([features(p, a) for p, a in zip(prompts, answers, strict=True)])
    return np.stack([m.decision_function(x) for m in models], axis=1)
