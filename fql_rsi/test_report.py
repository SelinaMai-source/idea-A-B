import unittest

from report import render, sign_flip_p, validate


def fixture():
    seeds = [42, 123, 2026]
    methods = {
        "drift": ["FQL-Online", "SNR-Only", "SNR-Decay-RSI", "RLPD-Balanced"],
        "stationary": ["ECS-Steering-RSI", "Uniform-Cost-Steering", "Uniform-Q-Steering",
                       "FQL-Online", "SSOR-RSI", "Greedy-RSI"],
    }
    runs = []
    for suite, names in methods.items():
        for idx, method in enumerate(names):
            for offset, seed in enumerate(seeds):
                rows = [
                    {"generation": g, "return": g + offset + idx, "success": 0.5, "jitter": 0.02}
                    for g in range(5, 0, -1)
                ]
                runs.append(dict(suite=suite, seed=seed, method=method, generations=rows))
    cfg = dict(env_name="example", seeds=seeds, offline_steps=10, n_gens=5,
               online_steps_per_gen=20, eval_episodes=3, smoke=False)
    return dict(config=cfg, methods=methods, backend="cpu", complete=True, runs=runs)


class ReportTests(unittest.TestCase):
    def test_exact_sign_flip(self):
        self.assertEqual(sign_flip_p([1, 2, 3]), 0.25)
        self.assertEqual(sign_flip_p([1, 1, 0]), 0.5)
        self.assertEqual(sign_flip_p([-1, 1, 1]), 1)
        self.assertEqual(sign_flip_p([0, 0, 0]), 1)

    def test_seed_summaries_and_all_comparisons(self):
        report = render(fixture())
        self.assertIn("| FQL-Online | 4.0000 ± 1.0000 | 6.0000 ± 1.0000 | 50.0000 ± 0.0000 "
                      "| 0.0200 ± 0.0000 | 5.5000 ± 1.0000 |", report)
        self.assertIn("SNR-Decay-RSI − FQL-Online | +2.0000, +2.0000, +2.0000", report)
        self.assertEqual(report.count(" − "), 7)
        self.assertIn("最小 p 值为 0.25", report)

    def test_single_seed_smoke(self):
        data = fixture()
        data["config"].update(smoke=True, seeds=[42], n_gens=1)
        data["runs"] = [run for run in data["runs"] if run["seed"] == 42]
        for run in data["runs"]:
            run["generations"] = run["generations"][-1:]
        report = render(data)
        self.assertIn("冒烟测试仅用于验证流程", report)
        self.assertNotIn("双侧 p", report)
        self.assertNotIn("第 4–5 代", report)

    def test_incomplete_or_inconsistent_matrix(self):
        for change in [
            lambda d: d.update(complete=False),
            lambda d: d["runs"].pop(),
            lambda d: d["runs"].append(d["runs"][0]),
            lambda d: d["config"]["seeds"].append(42),
            lambda d: d["methods"]["drift"].append("SNR-Only"),
            lambda d: d["runs"][0]["generations"].pop(),
            lambda d: d["runs"][0]["generations"][0].update(generation=1),
            lambda d: d["runs"][0].update(seed=43),
        ]:
            data = fixture()
            change(data)
            with self.assertRaises(ValueError):
                validate(data)

    def test_invalid_metric(self):
        for name, value in [("return", float("nan")), ("success", float("inf")),
                            ("success", 1.01), ("jitter", -0.1), ("jitter", False)]:
            data = fixture()
            data["runs"][0]["generations"][0][name] = value
            with self.assertRaises(ValueError):
                render(data)


if __name__ == "__main__":
    unittest.main()
