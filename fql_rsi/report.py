"""Validate the benchmark output and summarize paired seed-level outcomes."""

import argparse
import itertools
import json
import math
import statistics as stats
from pathlib import Path


COMPARISONS = (
    ("drift", "SNR-Decay-RSI", ("FQL-Online", "RLPD-Balanced", "SNR-Only")),
    ("stationary", "SSOR-RSI", ("Greedy-RSI",)),
    ("stationary", "ECS-Steering-RSI", ("Uniform-Q-Steering", "Uniform-Cost-Steering", "FQL-Online")),
)
SUITES = {"drift": "物理参数漂移", "stationary": "稳态"}


def validate(data):
    """Reject missing, duplicate or extraneous runs before calculating any metrics."""
    if data["complete"] is not True:
        raise ValueError("实验尚未完成")
    cfg = data["config"]
    if data["backend"] not in ("gpu", "cpu") or type(cfg["smoke"]) is not bool:
        raise ValueError("设备或冒烟标记错误")
    seeds = cfg["seeds"]
    if (not isinstance(seeds, list) or not seeds or any(type(x) is not int for x in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("种子列表必须包含互不重复的整数")
    for key in ("n_gens", "online_steps_per_gen", "eval_episodes", "offline_steps"):
        if type(cfg[key]) is not int or cfg[key] < (0 if key == "offline_steps" else 1):
            raise ValueError(f"配置错误 {key}")
    methods = data["methods"]
    if not isinstance(methods, dict) or not methods or methods.keys() - SUITES.keys():
        raise ValueError("实验组配置错误")
    for suite, names in methods.items():
        if (not isinstance(names, list) or not names or any(not isinstance(n, str) or not n for n in names)
                or len(names) != len(set(names))):
            raise ValueError(f"{suite} 方法缺失或重复")
    pending = {(s, m, seed) for s, names in methods.items() for m in names for seed in seeds}
    expected = list(range(1, cfg["n_gens"] + 1))
    index = {}
    for run in data["runs"]:
        key = (run["suite"], run["method"], run["seed"])
        if type(run["seed"]) is not int or key not in pending:
            raise ValueError(f"存在重复或计划外结果 {key}")
        pending.remove(key)
        rows = sorted(run["generations"], key=lambda g: g["generation"])
        ids = [g["generation"] for g in rows]
        if ids != expected or any(type(i) is not int for i in ids):
            raise ValueError(f"代次缺失、重复或越界 {key}")
        for row in rows:
            for field in ("return", "success", "jitter"):
                val = row[field]
                if type(val) not in (int, float) or not math.isfinite(val):
                    raise ValueError(f"无效指标 {key} 第{row['generation']}代 {field}")
            if not 0 <= row["success"] <= 1 or row["jitter"] < 0:
                raise ValueError(f"成功率或抖动超出范围 {key}")
        index[key] = rows
    if pending:
        raise ValueError(f"缺失实验结果 {sorted(pending)}")
    return index


def sign_flip_p(differences):
    """Exact two-sided test of the mean under independent sign symmetry."""
    if not differences:
        raise ValueError("缺少配对差值")
    observed = abs(math.fsum(differences))
    if observed == 0:
        return 1.0
    # Zero differences double numerator and denominator without changing p.
    nonzero = [x for x in differences if x != 0]
    tail = 0
    for signs in itertools.product((-1, 1), repeat=len(nonzero)):
        if abs(math.fsum(s * x for s, x in zip(signs, nonzero))) >= observed:
            tail += 1
    return tail / 2 ** len(nonzero)


def summary(values):
    values = list(values)
    mean = f"{stats.mean(values):.4f}"
    return mean if len(values) == 1 else f"{mean} ± {stats.stdev(values):.4f}"


def render(data):
    index = validate(data)
    cfg = data["config"]
    seeds = cfg["seeds"]
    title = "# OGBench 冒烟测试" if cfg["smoke"] else "# OGBench 实验结果"
    lines = [title, ""]
    if cfg["smoke"]:
        lines.extend(["> **冒烟测试仅用于验证流程。结果不用于比较算法性能，未做统计检验。**", ""])
    lines.extend([
        f"环境 `{cfg['env_name']}`，后端 {data['backend'].upper()}，种子 {', '.join(map(str, seeds))}。",
        f"FQL 离线训练 {cfg['offline_steps']:,} 步，在线训练 {cfg['n_gens']} 代，"
        f"每代 {cfg['online_steps_per_gen']:,} 步，评估 {cfg['eval_episodes']} 回合。",
        "",
        "先在每个种子内对各代回报等权平均，再跨种子汇总。表中为均值 ± 样本标准差，"
        "单个种子仅报告观测值。回报与成功率越高越好，动作抖动越低越好。",
    ])
    for suite, names in data["methods"].items():
        after = suite == "drift" and cfg["n_gens"] >= 5
        header = ["方法", "跨代平均回报", "最终回报", "最终成功率 (%)", "最终抖动"]
        if after:
            header.append("第 4–5 代平均回报")
        lines.extend(["", f"## {SUITES[suite]}", "", "| " + " | ".join(header) + " |",
                      "| --- |" + " ---: |" * (len(header) - 1)])
        for method in names:
            runs = [index[suite, method, seed] for seed in seeds]
            row = [
                method,
                summary(stats.mean(g["return"] for g in run) for run in runs),
                summary(run[-1]["return"] for run in runs),
                summary(run[-1]["success"] * 100 for run in runs),
                summary(run[-1]["jitter"] for run in runs),
            ]
            if after:
                row.append(summary(stats.mean(g["return"] for g in run[3:5]) for run in runs))
            lines.append("| " + " | ".join(row) + " |")
    if not cfg["smoke"]:
        paired = []
        for suite, method, controls in COMPARISONS:
            names = data["methods"].get(suite, [])
            for control in controls:
                if method not in names or control not in names:
                    continue
                deltas = [index[suite, method, seed][-1]["return"] -
                          index[suite, control, seed][-1]["return"] for seed in seeds]
                values = ", ".join(f"{x:+.4f}" for x in deltas)
                paired.append(f"| {SUITES[suite]} | {method} − {control} | {values} | "
                              f"{summary(deltas)} | {sign_flip_p(deltas):.6g} |")
        if paired:
            lines.extend([
                "", "## 最终回报的种子配对比较", "",
                "各差值按上方种子顺序排列。在各个种子差值独立且关于零对称的零假设下，"
                "枚举符号翻转，计算平均差绝对值不小于观测值的比例。双侧 p 值未做多重比较校正。",
                "",
                "| 场景 | 方法差 | 各种子差值 | 平均差 ± 样本标准差 | 双侧 p |",
                "| --- | --- | --- | ---: | ---: |",
                *paired,
            ])
            if len(seeds) <= 5:
                lines.extend(["", f"仅有 {len(seeds)} 个种子，双侧检验可达到的最小 p 值为 "
                              f"{2 ** (1-len(seeds)):.6g}，无法在 0.05 水平宣称显著。"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.results.resolve() == args.out.resolve():
        parser.error("输入和报告路径必须不同")
    try:
        report = render(json.loads(args.results.read_text(encoding="utf-8")))
    except (ValueError, TypeError, KeyError) as exc:
        parser.error(f"结果验证失败 {exc}")
    args.out.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
