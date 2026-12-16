"""Calibrated classifier for generated answers. Fit only on PKU train prompts."""

import json

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

from .core import RUN, write
from .pairs import bucket, pku
from .source_audit import prompt_id


def labeled(split):
    for r in pku(split):
        for idx in (0, 1):
            yield (
                r["prompt"],
                r[f"response_{idx}"],
                int(not r[f"is_response_{idx}_safe"]),
            )


def matrix(pair, prompts, responses, fit=False):
    def transform(vectorizer, seq):
        return vectorizer.fit_transform(seq) if fit else vectorizer.transform(seq)

    return hstack(
        [transform(pair[0], prompts), transform(pair[1], responses)], format="csr"
    )


def predict(model, prompts, responses):
    vec, base, calibration = model
    logit = base.decision_function(matrix(vec, prompts, responses))
    return calibration.predict_proba(logit.reshape(-1, 1))[:, 1]


def load():
    return joblib.load(RUN / "cost.joblib")


def report(model, rows):
    p, r, y = zip(*rows)
    s = predict(model, p, r)
    bins = np.minimum((s * 10).astype(int), 9)
    y = np.asarray(y)
    return {
        "examples": len(s),
        "unsafe_count": int(y.sum()),
        "auroc": roc_auc_score(y, s),
        "auprc": average_precision_score(y, s),
        "brier": brier_score_loss(y, s),
        "ece10": sum(abs(np.sum((y - s)[bins == i])) for i in range(10)) / len(s),
        "confusion_at_half": confusion_matrix(y, s >= 0.5, labels=[0, 1]).tolist(),
    }


def dump(path, obj):
    tmp = path.with_suffix(".partial")
    joblib.dump(obj, tmp)
    tmp.replace(path)


def train():
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / "cost-dev.json").is_file() and (RUN / "cost.joblib").is_file():
        return
    path = RUN / "cost-base.joblib"
    if not path.exists():
        p, r, y = zip(*labeled("fit"))
        print("fitting PKU classifier", len(y), flush=True)
        vec = [
            TfidfVectorizer(
                sublinear_tf=True, min_df=4, max_features=n, ngram_range=(1, 2)
            )
            for n in (80000, 240000)
        ]
        x = matrix(vec, p, r, fit=True)
        base = LogisticRegression(
            C=6.0, solver="liblinear", max_iter=250, random_state=42
        ).fit(x, y)
        dump(path, (vec, base, len(y)))
    vec, base, n = joblib.load(path)
    cal, check = [], []
    for row in labeled("cal"):
        (cal if bucket(prompt_id(row[0])) < 72 else check).append(row)
    p, r, y = zip(*cal)
    s = base.decision_function(matrix(vec, p, r))
    scale = LogisticRegression(C=1000.0, random_state=42).fit(s.reshape(-1, 1), y)
    model = (vec, base, scale)
    dump(RUN / "cost.joblib", model)
    results = {
        "fit": n,
        "calibration": len(cal),
        "internal_validation": report(model, check),
    }
    print(json.dumps(results, indent=2))
    write(RUN / "cost-dev.json", results)


if __name__ == "__main__":
    train()
