from importlib import import_module
import numpy as np
from itertools import combinations

m = import_module("06_WHI_MEM.method")


def test_optimal_one_step():
    scores = np.array([[1.0, 5.0, 2.0, 4.0]])
    assert (scores * m.top(scores, 2)).sum() == max(
        sum(pair) for pair in combinations(scores[0], 2)
    )
    assert not m.top(scores, 0).any()
    assert m.ou(0.3, 0) == 0.3 or np.isclose(m.ou(0.3, 0), 0.3)
    assert np.isclose(m.subsidy(0.0, 0.0)[20], 0.5)
    assert np.all(np.diff(m.subsidy(0.25, 0.9)) >= -1e-8)
