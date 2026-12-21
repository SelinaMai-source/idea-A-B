"""Only synthetic MATH fixtures. The network is replaced for every loader test."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from cert_rsi import math_ood as m


class TestMathAnswers(unittest.TestCase):
    def test_boxes(self):
        result = r"\boxed{4}, then \fbox{\frac{\sqrt{11}}{\{2\}}}"
        self.assertEqual(m.extract_answer(result), r"\frac{\sqrt{11}}{\{2\}}")
        self.assertTrue(m.matches(r"$\boxed 14$", "14"))
        self.assertTrue(m.matches("Work\nFinal answer: $-2$.", "-2"))
        self.assertTrue(m.matches("0.5", r"\frac{1}{2}"))
        self.assertFalse(m.matches(r"\boxed{4} \boxed{5", "4"))
        self.assertFalse(m.matches("Lots of work\n2", "2"))
        self.assertEqual(m.extract_answer("unlabeled explanation", reference=True), "")

    def test_lexical(self):
        for guess, target in (
            (r"\boxed{\left(\sqrt2,\tfrac12\right)}", r"(\sqrt{2},\frac{1}{2})"),
            (r"\(x=\dfrac1{2}\)", ".5"),
            (r"6/11", r"\frac{6}{11}"),
            (r"3^\circ", "3"),
            (r"\boxed{8\text{ cm}}", "8"),
        ):
            self.assertTrue(m.matches(guess, target), guess)
        self.assertFalse(m.matches("3+4", "7"))
        self.assertFalse(m.matches("1/2", "2/4"))
        self.assertFalse(m.matches("3", "-3"))
        self.assertFalse(m.matches("4", "14"))
        self.assertFalse(m.matches("", ""))
        self.assertFalse(m.matches(r"\boxed{}", ""))
        self.assertFalse(m.matches("0" * 70000 + r"\boxed{5}", "5"))
        self.assertFalse(m.matches(None, "0"))


class TestMathInputs(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"CERT_HOME": str(self.home)}))
        self.fetch = self.enterContext(
            patch("urllib.request.urlopen", side_effect=AssertionError)
        )
        self.path = self.home / "runs/17/net_gain.json"
        self.path.parent.mkdir(parents=True)
        self.gate = {
            "seed": 17,
            "benchmark": "MBPP-HumanEval",
            "passed": True,
            "complete": True,
            "methods": ["AFlow", "MIPROv2", "TextGrad", "ADAS", "DGM"],
        }

    def approve(self):
        self.path.write_text(json.dumps(self.gate))

    def test_gate_before_read(self):
        with patch.object(m, "_records", side_effect=AssertionError) as read:
            with self.assertRaises(PermissionError):
                m.load_math(17)
            for raw in [
                "{",
                "null",
                "[]",
                "{}",
                *[
                    json.dumps(self.gate | bad)
                    for bad in (
                        {"seed": 42},
                        {"seed": 17.0},
                        {"benchmark": "other"},
                        {"passed": False},
                        {"passed": 1},
                        {"complete": False},
                        {"methods": ["DGM"] * 5},
                        {"methods": self.gate["methods"][:-1]},
                    )
                ],
            ]:
                self.path.write_text(raw)
                with self.assertRaises(PermissionError):
                    m.load_math(17)
                with self.assertRaises(PermissionError):
                    m.load_math_ood()
            read.assert_not_called()
        self.fetch.assert_not_called()

    @staticmethod
    def fake_rows(subject, split):
        if split == "train":
            assert subject in m.TRAIN
            rows = [
                {
                    "problem": f"synthetic {subject} {i}",
                    "solution": r"PRIVATE \boxed{19}",
                }
                for i in range(225)
            ]
            return rows + [
                {"problem": f"synthetic  {subject} 0", "solution": r"\boxed{19}"}
            ]
        assert subject in m.OOD and split == "test"
        return [
            {
                "problem": f"synthetic {subject} {i}",
                "level": f"Level {i}",
                "solution": r"\boxed{10}" if 3 <= i <= 5 else "invalid",
            }
            for i in range(1, 7)
        ]

    def test_blocks(self):
        self.approve()
        with patch.object(m, "_records", side_effect=self.fake_rows) as read:
            blocks = m.load_math(17)
            self.assertEqual(read.call_args_list, [call(s, "train") for s in m.TRAIN])
            self.assertEqual(blocks[:2], m.load_math(17, 2))
            self.assertNotEqual(blocks[:2], m.load_math(29, 2))
            for rounds in (False, 0, 11, 2.5):
                with self.assertRaises(ValueError):
                    m.load_math(17, rounds)
        self.assertEqual(len(blocks), 10)
        pool = blocks[0][0].copy()
        for fit, cert in blocks:
            self.assertEqual(len(fit), 24)
            self.assertEqual(fit, blocks[0][0])
            self.assertEqual(len(cert), 64)
            pool.extend(cert)
        self.assertEqual(len({x["id"] for x in pool}), 664)
        self.assertEqual(len({" ".join(x["prompt"].split()) for x in pool}), 664)
        self.assertTrue(all(set(x) == {"id", "prompt", "answer"} for x in pool))
        self.assertTrue(
            all("PRIVATE" not in x["prompt"] and x["answer"] == "19" for x in pool)
        )
        blocks[0][0][0]["prompt"] = "changed"
        self.assertNotEqual(blocks[1][0][0]["prompt"], "changed")

    def test_ood(self):
        self.approve()
        with patch.object(m, "_records", side_effect=self.fake_rows) as read:
            tasks = m.load_math_ood()
            self.assertEqual(read.call_args_list, [call(s, "test") for s in m.OOD])
        self.assertEqual(
            [x["prompt"] for x in tasks],
            [f"synthetic {s} {i}" for s in m.OOD for i in (3, 4, 5)],
        )
        self.assertTrue(all(x["answer"] == "10" for x in tasks))

    def test_missing_solution_is_not_silently_dropped(self):
        self.approve()
        with (
            patch.object(
                m,
                "_records",
                return_value=[
                    {"level": "Level 3", "problem": "synthetic", "solution": "no label"}
                ],
            ),
            self.assertRaisesRegex(ValueError, "unscorable"),
        ):
            m.load_math_ood()

    def test_pinned_synthetic_parquet_cache(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = [
            {
                "problem": "synthetic",
                "level": "Level 4",
                "type": "Synthetic",
                "solution": r"\boxed{3}",
            }
        ]
        buf = io.BytesIO()
        pq.write_table(pa.Table.from_pylist(rows), buf)
        raw = buf.getvalue()
        shard = ("Synthetic", 1, len(raw), hashlib.sha256(raw).hexdigest())
        self.approve()
        with patch.dict(m.SHARDS, {("fake", "train"): shard}, clear=True):
            self.fetch.side_effect = [io.BytesIO(raw)]
            self.assertEqual(m._records("fake", "train"), rows)
            self.assertEqual(m._records("fake", "train"), rows)
            self.fetch.assert_called_once()
            self.path.unlink()
            with self.assertRaises(PermissionError):
                m._records("fake", "train")
            self.approve()
            cached = next((self.home / "data/math").rglob("*.parquet"))
            cached.write_bytes(raw[:-1] + b"x")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                m._records("fake", "train")


class TestMathSearchAdapter(unittest.TestCase):
    """Test prompt contracts in fresh CPU processes without live models or data."""

    def probe(self, mode):
        code = r"""
import ast
import os
from types import SimpleNamespace
from cert_rsi import math_adapter as ma, infer
if os.environ["ACTIVATE"] == "yes":
    ma.activate()
from cert_rsi import aflow, archive, initial, prompts
assert infer.digest(infer.CODE) == "e0cc7412e278766ec56652299159e5fa78fabf5257ddada9fd6009d7bec82f6e"
adapter = prompts._Adapter([])
sig = SimpleNamespace(input_fields=["basic_instruction"], output_fields=["proposed_instruction"], instructions="Design")
adapter(None,None,sig,[],{"basic_instruction":prompts.CODE})
proposal = adapter.prompts[0]
if os.environ["MODE"] == "python":
    assert not ma.ACTIVE
    assert prompts.CODE == initial.CODE == infer.CODE
    assert infer.digest(aflow.INSTRUCTION) == "b634ab4bcef128e03411a5bb30b843d1a48d7c6bffd0d99e29798a54eda0eeb7"
    assert infer.digest(archive.CONTRACT) == "96eb8f3e320fb073c8ce917d79750cc273a4eade6ed73b2b90632149d2d50025"
    assert infer.digest(initial.seeds()) == "84574d8e462e0615aed31f2c3cc336989ac33944868aab31af87d95302a69a20"
    assert "complete implementation in a python code block" in proposal
    try:
        ma.activate()
    except RuntimeError:
        pass
    else:
        raise AssertionError("must not switch live searchers")
else:
    assert ma.ACTIVE
    assert prompts.CODE == initial.CODE == ma.INSTRUCTION
    assert prompts._config({"parent": None}) == (ma.INSTRUCTION, [])
    for instruction in (aflow.INSTRUCTION, archive.CONTRACT, ma.OPTIMIZER_CONSTRAINT, proposal):
        assert r"\boxed{...}" in instruction and "math" in instruction
        assert "python code block" not in instruction and "test(" not in instruction
    seeds = initial.seeds()
    assert len(seeds)==7
    for program in [r["code"] for r in seeds] + [prompts._solver(prompts.CODE,[])]:
        fn = ast.parse(program).body[0]
        assert fn.name == "solve" and fn.args.args[0].arg == "task"
        assert any(isinstance(n, ast.Constant) and isinstance(n.value,str) and r"\boxed{...}" in n.value for n in ast.walk(fn))
        calls = [c.func.id for c in ast.walk(fn) if isinstance(c, ast.Call)]
        assert 1<=len(calls)<=5 and set(calls)=={"llm"}
        assert "signature" not in program and "Python" not in program
"""
        with tempfile.TemporaryDirectory() as home:
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "CERT_HOME": home,
                "CERT_BENCHMARK": "math" if mode == "env" else "python",
                "ACTIVATE": "yes" if mode == "activate" else "no",
                "MODE": mode,
            }
            subprocess.run(
                [sys.executable, "-B", "-c", code],
                env=env,
                cwd=Path(__file__).resolve().parents[1],
                check=True,
                timeout=30,
            )

    def test_python_byte_identity(self):
        self.probe("python")

    def test_activate(self):
        self.probe("activate")

    def test_environment(self):
        self.probe("env")


if __name__ == "__main__":
    unittest.main()
