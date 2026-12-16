"""Table 9. Only worker scheduling and compact output differ from run_retrieval.py."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from .download import BASE, SOURCES, sha

ROOT = Path(__file__).resolve().parents[2]
REPO = BASE / "repos/LongMemEval"
REV = "9e0b455f4ef0e2ab8f2e582289761153549043fc"
DATA = BASE / "data/longmemeval_m"
DIGEST = "fb5413e3b077c62927daab794836991a2fcfa61ceacab57dc679fb02daaff2d9"
TARGETS = {"bm25": 0.634, "contriever": 0.723, "stella": 0.720}


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def signature(method):
    head = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    if head != REV or sha(DATA) != DIGEST:
        raise ValueError("Unexpected official data or code revision")
    subprocess.run(["git", "-C", REPO, "diff", "--exit-code", "HEAD", "--", "src"], check=True)
    files = {}
    if method != "bm25":
        files = json.loads((BASE / "source" / (method + ".verified")).read_bytes())
        if not files or any(sha(BASE / name) != digest for name, digest in files.items()):
            raise ValueError("Model file checksum error")
    return dict(source=head, dataset=SOURCES["long"], sha256=DIGEST, model=SOURCES.get(method),
                model_files=files, retriever="flat-" + method, granularity="session",
                index_expansion_method="none", runner_sha256=sha(Path(__file__)),
                packages={mod: importlib.metadata.version(mod) for mod in
                          ["torch", "transformers", "numpy", "rank-bm25", "scikit-learn", "tokenizers"]},
                python=sys.version.split()[0])


def exclusion(entry):
    if "_abs" in entry["question_id"]:
        return "abstention"
    if not any(t.get("has_answer") for s in entry["haystack_sessions"] for t in s if t["role"] == "user"):
        return "no_user_target"
    return None


def aggregate(rows):
    if len(rows) != 500 or len({r["id"] for r in rows}) != 500:
        raise ValueError("Incomplete or duplicate LongMemEval questions")
    included = [r for r in rows if not r["excluded"]]
    scores = {key: sum(r["metrics"][key] for r in included) / len(included)
              for key in ("recall_all@5", "recall_all@10", "ndcg_any@5", "ndcg_any@10")}
    return dict(n=len(included), abstention=sum(r["excluded"] == "abstention" for r in rows),
                no_user_target=sum(r["excluded"] == "no_user_target" for r in rows), **scores)


def run(method):
    sig = signature(method)
    key = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()
    cache = BASE / "artifacts/long" / key
    os.chdir(BASE / "models")
    sys.path.insert(0, str(REPO))
    import torch
    from src.retrieval import run_retrieval as official

    # Author's worker selects GPU by process name. Reuse a single initialized master.
    args = SimpleNamespace(retriever=sig["retriever"], granularity="session",
                           cache_dir=str(BASE / "models"), index_expansion_method="none")
    official.mp.current_process().name = "Worker-1"
    master = official.DenseRetrievalMaster(args, gpu_id=0)
    official.DenseRetrievalMaster = lambda args, gpu_id: master
    official.tqdm = lambda items: items
    data = json.loads(DATA.read_bytes())
    if len(data) != 500:
        raise ValueError("Wrong split")
    rows = []
    for i, item in enumerate(data):
        ckpt = cache / f"{i:03d}.json"
        if ckpt.exists():
            row = json.loads(ckpt.read_bytes())
        else:
            start = time.monotonic()
            result, = official.batch_get_retrieved_context_and_eval([item], args)
            ret = result["retrieval_results"]
            ranked = [r["corpus_id"] for r in ret["ranked_items"]]
            if len(ranked) != len(item["haystack_sessions"]):
                raise ValueError("Lost a session")
            needed = {s for s in ranked if "answer" in s}
            metrics = ret["metrics"]["session"]
            # Independent check of the all-evidence definition.
            for k in (5, 10):
                if metrics[f"recall_all@{k}"] != float(needed <= set(ranked[:k])):
                    raise ValueError("Metric mismatch")
            row = dict(id=item["question_id"], excluded=exclusion(item), metrics=metrics,
                       ranking=ranked, seconds=time.monotonic()-start,
                       peak_bytes=torch.cuda.max_memory_allocated())
            save(ckpt, row)
        if row["id"] != item["question_id"] or row["excluded"] != exclusion(item):
            raise ValueError("Wrong resume key")
        rows.append(row)
        if i % 25 == 0 or i == 499:
            print(method, i+1, "/500", round(sum(r["seconds"] for r in rows), 2), "s", flush=True)
    reduced = [dict(id=r["id"], excluded=r["excluded"], metrics={
        k: r["metrics"][k] for k in ("recall_all@5","recall_all@10","ndcg_any@5","ndcg_any@10")
    }) for r in rows]
    stats = aggregate(reduced)
    value = stats["recall_all@5"]
    report = dict(**sig, resume_key=key, scores=stats, target=TARGETS[method],
                  difference=value-TARGETS[method], peak_allocated_bytes=max(r["peak_bytes"] for r in rows),
                  retrieval_seconds=sum(r["seconds"] for r in rows), rows=reduced)
    save(ROOT / "reproduction" / f"long_{method}.json", report)
    print(stats, flush=True)
    del master
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=TARGETS)
    run(parser.parse_args().method)
