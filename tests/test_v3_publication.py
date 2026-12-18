import unittest
import tempfile
from pathlib import Path
from realv2.core import ROOT, read
from realv2.panel.common import average
from suite3 import publish, risk


class ReportTest(unittest.TestCase):
    def test_completed_cells_and_tamper_guard(self):
        sample = ROOT / "03_NG_CVaR_SI/results/dev_v3/completed.json"
        data = read(sample)
        cells = {
            m: {
                x["task"] + "/" + str(x["level"]): x["scores"][m]
                for x in data["cells"]
                if x["revision"] == 0 and x["level"] == 20
            }
            for m in risk.METHODS
        }
        row = dict(
            seed=17,
            revision=0,
            reason=risk.ROUNDS[0],
            scores={m: average(v.values()) for m, v in cells.items()},
            cells=cells,
        )
        row["failed"] = risk.fail(row)
        self.assertTrue(row["failed"])
        r = dict(
            stage="03",
            metrics=risk.METRICS,
            dev=[row],
            test=[],
            locked=True,
            ablations=risk.ABLATIONS,
            full=risk.FULL,
            primary=risk.PRIMARY,
            protocol="Development-only renderer test",
        )
        with tempfile.TemporaryDirectory() as t:
            f = Path(t)
            publish.materialize(r, risk, f)
            p = f / "REPORT_v3.md"
            p.write_text(p.read_text().replace("33.8500", "32.8500"))
            with self.assertRaises(ValueError):
                publish.verify(f)

    def test_cluster_alignment(self):
        d = publish.cluster(
            [[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ["u", "u", "v"],
        )
        self.assertEqual(d["clusters"], 2)
        self.assertAlmostEqual(d["difference"], 1.0 / 3)
        self.assertEqual(d["draws"], 10000)
