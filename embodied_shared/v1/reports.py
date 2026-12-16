"""Deterministic views over archived scores. No dependency on live GPU or raw datasets."""

import json
import math
import statistics
import yaml
from .long import ROOT, REV, BASE, DIGEST, aggregate, TARGETS, sha, save
from .protocol import SEEDS, PASS
from .version_check import RELEASE, PINNED
from . import cifar

EVIDENCE = ROOT / "reproduction"
FIELDS = "key directions method code paper locator metric target model command limitation".split()


def load(path):
    return json.loads(path.read_text())


def hypotheses():
    return yaml.safe_load((EVIDENCE / "experiments.yaml").read_text())


def validate_long(key):
    path = EVIDENCE / f"long_{key}.json"
    result = load(path)
    if (
        result["source"] != REV
        or result["sha256"] != DIGEST
        or result["target"] != TARGETS[key]
        or result["retriever"] != "flat-" + key
        or result["granularity"] != "session"
        or result["index_expansion_method"] != "none"
    ):
        raise ValueError("Changed benchmark")
    if key != "bm25" and not result["model_files"]:
        raise ValueError("Missing weights")
    rows = result["rows"]
    if any(
        r["excluded"] not in (None, "abstention", "no_user_target")
        or any(not 0 <= v <= 1 for v in r["metrics"].values())
        for r in rows
    ):
        raise ValueError("Invalid row")
    scores = aggregate(rows)
    if (
        any(
            not math.isclose(v, result["scores"][k], rel_tol=0, abs_tol=1e-14)
            for k, v in scores.items()
        )
        or scores["n"] != 419
        or scores["abstention"] != 30
    ):
        raise ValueError("Aggregation differs from official masks")
    if scores["recall_all@5"] - TARGETS[key] != result["difference"]:
        raise ValueError("Difference error")
    evidence = load(EVIDENCE / "long_version_audit.json")
    if evidence["script_sha256"] != PINNED or evidence["data_sha256"] != DIGEST:
        raise ValueError("Unexpected version check source")
    for rev, stats in zip([REV, RELEASE], diagnose(result)):
        official = evidence["methods"][key][rev]
        for metric, value in zip(
            ["recall_all@5", "ndcg_any@5", "recall_all@10", "ndcg_any@10"],
            stats[2:],
            strict=True,
        ):
            if not math.isclose(official[metric], value, rel_tol=0, abs_tol=1e-14):
                raise ValueError("Original program and archived scores differ")
    return result


def cifar_results():
    records = {}
    for key, target in cifar.TARGETS.items():
        path = EVIDENCE / f"cifar_{key}.json"
        if not path.exists():
            continue
        data = load(path)
        required = (
            ["tent-code", "robustbench-code"] if key == "tent_wrn" else ["cotta-code"]
        )
        required.append("autoattack-code")
        if (
            data["model_sha256"] != cifar.WEIGHT_SHA
            or data["dataset_sha256"] != cifar.DATA_SHA
            or data["source"] != {name: cifar.TAGS[name] for name in required}
            or data["reference"] != target
            or data["n_per_condition"] != 10000
            or data["batch"] != 200
            or any(
                data[field] != value
                for field, value in cifar.combine(key, data["runs"]).items()
            )
        ):
            raise ValueError("CIFAR-10-C evidence")
        gpu = load(EVIDENCE / f"gpu_{key}.json")
        if gpu["after_MiB"] < gpu["before_MiB"] - 256:
            raise ValueError("GPU allocation after evaluation")
        value = data["mean"]
        passed = (
            abs(value - target) <= cifar.SPREAD + 1e-12
            if key == "cotta"
            else round(value, 1) == target
        )
        records[key] = dict(
            value=value,
            target=target,
            status="ADAPTED"
            if key == "tent_wrn"
            else "CHECKPOINT_VERIFIED"
            if passed
            else "MISMATCH",
            seconds=data["seconds"],
            gpu=gpu,
            artifact=str(path.relative_to(ROOT)),
            artifact_sha256=sha(path),
            n=data["n"],
            sample_std=data["sample_std"],
        )
    return records


def inventory():
    sources = load(EVIDENCE / "sources.json")
    rows = []
    for raw in yaml.safe_load((EVIDENCE / "targets.yaml").read_text()):
        r = dict(zip(FIELDS, raw, strict=True))
        r["directions"] = r["directions"].split()
        r["repository"] = sources.get(r["code"])
        if r["paper"] and not r["paper"].startswith("https"):
            r["paper"] = "https://arxiv.org/pdf/" + r["paper"]
        key = r["key"]
        r.update(
            status="BLOCKED" if r["limitation"] else "PENDING",
            value=None,
            difference=None,
            artifact=None,
        )
        if key in TARGETS and (EVIDENCE / f"long_{key}.json").exists():
            res = validate_long(key)
            value = res["scores"]["recall_all@5"]
            passed = round(value, 3) == r["target"]
            status = (
                ("REPRODUCED" if key == "bm25" else "CHECKPOINT_VERIFIED")
                if passed
                else "MISMATCH"
            )
            r.update(
                value=value,
                difference=value - r["target"],
                status=status,
                artifact=f"reproduction/long_{key}.json",
                model_revision=res["model"],
                checksums=res["model_files"],
                dataset_sha256=DIGEST,
            )
            _, release_n, release_value, *_ = diagnose(res)[1]
            r["release"] = dict(
                source=RELEASE,
                n=release_n,
                value=release_value,
                difference=release_value - r["target"],
                within_precision=round(release_value, 3) == r["target"],
                evidence="reproduction/long_version_audit.json",
            )
            if not passed:
                r["limitation"] = (
                    "当前作者脚本的 419 题口径未达论文精度。不同分母见下表。"
                )
        if key == "cotta":
            r.update(
                spread=cifar.SPREAD,
                dataset_sha256=cifar.DATA_SHA,
                checksums={"Standard.pt": cifar.WEIGHT_SHA},
            )
            measured = cifar_results()
            if key in measured:
                r.update(measured[key])
                r["difference"] = r["value"] - r["target"]
                r["limitation"] = "仅检验最高强度的标准顺序。未进行情绪任务迁移。"
        if key == "lola" and (EVIDENCE / "lola.json").exists():
            data = load(EVIDENCE / "lola.json")
            vals = [(x["ret1"] + x["ret2"]) / 2 for x in data["rows"]]
            if (
                len(vals) != 50
                or data["source"] != r["repository"]["sha"]
                or statistics.mean(vals) != data["mean"]
                or statistics.stdev(vals) != data["sample_std"]
            ):
                raise ValueError("LOLA evidence")
            diff = data["mean"] - r["target"]
            r.update(
                value=data["mean"],
                difference=diff,
                artifact="reproduction/lola.json",
                status="REPRODUCED" if abs(diff) <= data["spread"] else "MISMATCH",
                spread=data["spread"],
                sample_std=data["sample_std"],
                limitation="只验收 IPD 的 R 列，不外推到 TFT、IMP 或 Overcooked。",
            )
        if r["value"] is not None:
            gpu = load(EVIDENCE / f"gpu_{key}.json")
            if gpu["after_MiB"] < gpu["before_MiB"] - 256:
                raise ValueError("VRAM not released")
            r.update(gpu=gpu, artifact_sha256=sha(ROOT / r["artifact"]))
        rows.append(r)
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Duplicate baseline")
    return rows


def extra_checks():
    # This reads authors' exported outcomes, without generating new actions.
    root = BASE / "repos/reflexion-code/alfworld_runs/root/reflexion_run_logs"
    rows = []
    for k in range(15):
        file = root / f"env_results_trial_{k}.json"
        results = load(file)
        if len({v["name"] for v in results}) != 134 or len(results) != 134:
            raise ValueError("Incomplete Reflexion logs")
        rows.append(
            dict(
                trial=k, solved=sum(v["is_success"] for v in results), sha256=sha(file)
            )
        )
    save(EVIDENCE / "reflexion_log_audit.json", rows)


def diagnose(result):
    rows = result["rows"]
    tests = [
        ("官方当前", [r for r in rows if not r["excluded"]]),
        ("2024 发布脚本", [r for r in rows if r["excluded"] != "abstention"]),
        ("全量诊断 ADAPTED", rows),
    ]
    return [
        (
            name,
            len(part),
            *[
                statistics.mean(r["metrics"][k] for r in part)
                for k in ["recall_all@5", "ndcg_any@5", "recall_all@10", "ndcg_any@10"]
            ],
        )
        for name, part in tests
    ]


def historical(folder):
    raw = load(ROOT / folder / "results/metrics.json")["raw"]
    if folder.startswith("06"):
        keys = ["long_recall", "probes"]
    elif folder.startswith("07"):
        keys = ["success", "questions", "friction"]
    else:
        return {}
    out = {}
    for mode in sorted({s.rsplit("/", 1)[0] for s in raw if "/hard/" in s}):
        rows = [v for k, v in raw.items() if k.rsplit("/", 1)[0] == mode]
        out[mode] = {key: statistics.mean(r[key] for r in rows) for key in keys}
    return out


def table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        "",
    ]


def number(n):
    return "—" if n is None else f"{n:.6f}"


def reports():
    info = inventory()
    yield (
        EVIDENCE / "manifest.json",
        json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )
    checks = load(EVIDENCE / "checks.json")
    mm = checks["02"]
    dial = checks["07"]
    logs = load(EVIDENCE / "reflexion_log_audit.json")
    cre = checks["09"]
    prism = checks["10"]
    model = load(EVIDENCE / "qwen_files.json")
    shards = [v for k, v in model["files"].items() if k.endswith(".safetensors")]
    if (
        len(shards) != 5
        or any(len(v["sha256"]) != 64 for v in shards)
        or prism["utterances"] != sum(prism["score_histogram"].values())
        or prism["utterances"]
        != sum(int(k) * v for k, v in prism["user_response_count_histogram"].items())
        or prism["utterance_users"]
        != sum(prism["user_response_count_histogram"].values())
    ):
        raise ValueError("Resource audit inconsistent")
    doc = [
        "# 论文复现与资源审计 · 12.12_v1",
        "",
        "正式状态仅采用原任务的作者程序。确定性指标按论文小数位验收，随机回报按作者给出的标准差区间验收。缺少可靠数值锚点的图不做目测验收。",
        "",
        "完整来源、SHA、数据、权重校验值、候选命令和实际输出见 [机器清单](reproduction/manifest.json) 和 [仓库锁定表](reproduction/sources.json)。未执行项目的命令只用于定位原始入口。空白表示未取得实测值。",
        "",
    ]
    ids = {k: i for i, k in enumerate(hypotheses())}
    info.sort(key=lambda r: min(ids[k] for k in r["directions"]))
    rows = []
    for r in info:
        label = r["method"]
        if r["artifact"]:
            label = f"[{label}]({r['artifact']})"
        paper = f"[{r['locator']}]({r['paper']})" if r["paper"] else "—"
        goal = "—" if r["target"] is None else str(r["target"])
        if r["key"] == "stella":
            goal = "0.720"
        if r["key"] == "cotta":
            goal += " ± 0.1"
        if r["key"] == "lola":
            goal += " ± 0.19"
        rows.append(
            (
                "/".join(r["directions"]),
                label,
                paper,
                r["metric"],
                goal,
                number(r["value"]),
                number(r["difference"]),
                r["status"],
                r["limitation"] or "—",
            )
        )
    doc += table(
        [
            "方向",
            "方法",
            "原文",
            "指标",
            "目标",
            "本机",
            "本机 − 论文",
            "状态",
            "限制或范围",
        ],
        rows,
    )
    doc += [
        "## LongMemEval 的分母核查",
        "",
        f"[原始 M 数据](https://huggingface.co/datasets/xiaowu0162/longmemeval) SHA-256 为 `{DIGEST}`。锁定会话粒度与 K=V，只索引用户消息，按作者的 recall_all 统计是否找全证据。作者工作进程按题调用，复用已加载模型。原始文本与完整排名保留在本机，提交逐题指标。",
        "",
        "当前 [作者实现](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/retrieval/run_retrieval.py) 跳过 30 个拒答问题及 51 个无用户侧目标的问题。与 [发布版本](https://github.com/xiaowu0162/LongMemEval/blob/6a92d1ab7a7f8815525e43048f752f59e1d711a9/src/retrieval/run_retrieval.py) 的检索目录差异仅涉及汇总筛选和日志。旧版仅去掉拒答。下表使用同一组 500 份预测重新汇总，没有改排名、模型、预处理或检索参数。",
        "",
    ]
    diagnostics = []
    for r in info:
        if r["key"] in TARGETS and r["artifact"]:
            result = load(ROOT / r["artifact"])
            for name, n, *vals in diagnose(result):
                diagnostics.append((r["method"], name, n, *map(number, vals)))
    doc += table(
        ["检索器", "汇总规则", "题数", "Recall@5", "NDCG@5", "Recall@10", "NDCG@10"],
        diagnostics,
    )
    doc += [
        "对 [两版程序逐项复算](reproduction/long_version_audit.json) 时，核对了原始数据、题号、检索目录差异及脚本哈希，并分别运行两版未改动的汇总代码。Contriever 在 2024 版本为 340/470，按三位小数为 0.723，与 Table 9 的 Recall@5 一致。该项历史版本结果独立保留。当前版本为 289/419，仍记为 MISMATCH。按逐题二元命中求均值，419 题无法产生舍入为 0.634 的值，500 题也无法产生 0.723。仅凭表中数字无法推断作者实际采用的全部筛选条件。",
        "",
        "空目标集合会使作者代码中的 `all([])` 为真。BM25 全量结果的四个数按三位小数与 Table 9 一致，但它改变了官方筛选条件，不能用来覆盖当前脚本的差异。无作者确认前不以全量口径验收。正式复现用 NumPy 1.26.3、rank-bm25 0.2.2、Transformers 4.43.3。本机 Python 3.12 与 PyTorch 2.5.1+cu124 不同于作者推荐的 3.9 和 2.3.1。没有重新选种子或用测试集选择软件版本。",
        "",
        "[检索分母图](06_WHI_MEM/results/plot_retrieval_audit_v1.png) · [LOLA 训练分布](04_BASC/results/plot_lola_reproduction_v1.png) · [作者日志曲线](08_DR_CR/results/plot_log_audit_v1.png)",
        "",
        "## 阶段检查与作者日志复算",
        "",
        f"- [MMToM-QA](02_CS_BToM/results/plot_alignment_audit_v1.png) 的 {mm['questions']} 题涉及 {mm['episodes']} 个视频。问题与多模态表示在时段、视频、题型和答案上对齐 {mm['representation_alignment']} 题。抽取作者名称替换表后，题干完全一致 {mm['normalized_matches']} 题。inference_raw 按行仅 {mm['raw_matches']['answer']} 个答案一致，不能直接拼接。Python 解析 text_parsing.py 时在第 {mm['parser_error']['line']} 行起的提示语报错。HTTP 后缀 Range 返回 403，HTTPS 的证书主机名不符。未下载完整视频。另见 [视频开放问题](https://github.com/chuanyangjin/MMToM-QA/issues/6)。",
        f"- [{model['model']}](reproduction/qwen_files.json) 的 {len(shards)} 个分片已对照版本 `{model['revision']}` 的 LFS 哈希核验，共 {sum(v['bytes'] for v in shards):,} 字节。没有调用 Qwen 替换原论文模型。",
        f"- Overcooked-AI 在 {len(checks['04']['start_state_action_pairs'])} 个布局的初始状态检查 {sum(checks['04']['start_state_action_pairs'].values())} 组动作。只验证转移接口。COLE 训练分支 cross_evaluation.py 留有多组 TBD，网页模型和 BC 文件夹可读。",
        f"- MemoryBank 英文和中文各核到 {checks['06']['en']['probes']}、{checks['06']['cn']['probes']} 个问题。人工打分未执行。",
        f"- [DialFRED](07_AW_EVOI/results/plot_split_audit_v1.png) 人工问答按 train、valid_seen、valid_unseen 划分为 {dial['split']['train']}、{dial['split']['valid_seen']}、{dial['split']['valid_unseen']} 行。跨集合重复 (task, trial) 数为 {dial['overlapping_trials']}。S3 对象和目录分别实测 403。另见 [权重问题](https://github.com/xfgao/DialFRED/issues/19)。[E.T. 社区备份](https://github.com/alexpashevich/E.T./issues/13) 的 ZIP 目录可读取，仅有通用模型，缺专用权重。",
        f"- [PRISM](10_LC_NBA/results/plot_feedback_audit_v1.png) 有 {prism['survey_rows']:,} 份问卷，{prism['conversation_users']:,} 人参与 {prism['conversations']:,} 段对话。逐条检查 {prism['utterances']:,} 个评分与对话及用户的关联，未关联对话和评分分别有 {prism['unlinked_conversations']}、{prism['unlinked_utterances']} 条。没有推断家庭关系。",
        f"- [Reflexion 日志](reproduction/reflexion_log_audit.json) 第 12 轮累计解出 {logs[11]['solved']}/134，第 15 轮为 {logs[14]['solved']}/134。后续轮次未用于替换论文轮次。日志复算不算独立复现。",
        f"- CREMA-D 的 {cre['actors']} 位说话人、{cre['clips']} 个片段共 {cre['votes_rows']} 行投票。逐行检查六类票数与总票数，行平均熵 {cre['mean_entropy_bits']:.6f} bit。没有将多种呈现条件拼成单一标签，也未开展迁移实验。",
        "",
        "## 开销与执行记录",
        "",
    ]
    controls = cifar_results()
    yield (
        EVIDENCE / "cifar_manifest.json",
        json.dumps(controls, indent=2, ensure_ascii=False) + "\n",
    )
    if controls:
        doc += [
            "**CIFAR-10-C 权重复评**",
            "",
            "使用 [公开镜像](https://huggingface.co/datasets/torch-uncertainty/CIFAR-C/blob/main/CIFAR-10-C.tar)，核对 [TensorFlow Datasets 原包摘要](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/cifar10_corrupted.txt)。作者 [Tent 示例](https://github.com/DequanWang/tent) 每次改变损坏类型或强度都重置。其参照值来自 README。其余为 [CoTTA 表 2](https://arxiv.org/pdf/2203.13591) 的连续顺序。这里报告强度 5 的 15 类宏平均。CoTTA 论文报告五次随机运行的波动，未找到五个编号。此处依计划用 42、123、2026、777、999 分别从源模型开始连续适应。其余脚本保留默认种子 1。对照方法不计入新增的必要基线数。",
            "",
        ]
        names = dict(
            source="Source",
            norm="BN",
            tent_continual="Tent continual",
            cotta="CoTTA",
            tent_wrn="Tent WRN 示例",
        )
        doc += table(
            ["运行", "总样本量", "参考误差 %", "实测误差 %", "耗时 s", "状态"],
            [
                (
                    f"[{names[k]}]({v['artifact']})",
                    v["n"],
                    v["target"],
                    number(v["value"]),
                    round(v["seconds"], 1),
                    v["status"],
                )
                for k, v in controls.items()
            ],
        )
    if "cotta" in controls:
        doc += [
            "[逐类误差图](09_DE_TTA/results/plot_cifar_reproduction_v1.png) 中 CoTTA 的误差棒表示五个种子的样本标准差。",
            "",
        ]
    measured = [r for r in info if r["artifact"]]
    for r in measured:
        gpu = r["gpu"]
        msg = f"- {r['method']} 进程前后空闲显存 {gpu['before_MiB']} / {gpu['after_MiB']} MiB。"
        if r["key"] in TARGETS:
            res = load(ROOT / r["artifact"])
            msg += f"检索及评分合计 {res['retrieval_seconds']:.2f} 秒，PyTorch 峰值分配 {res['peak_allocated_bytes'] / 2**20:.1f} MiB。时间不含数据读取及模型加载。"
        if r["key"] == "cotta":
            msg += f"五次完整评测的平均误差 {r['value']:.6f}%，样本标准差 {r['sample_std']:.6f} 个百分点。"
        if r["key"] == "lola":
            msg += f"使用作者随机初始化的 50 次训练，每次 200 次更新。两人的末步回报先取平均，跨次样本标准差 {r['sample_std']:.6f}。"
        doc.append(msg)
    yield ROOT / "REPRODUCTION_REPORT.md", "\n".join(doc) + "\n"
    summary = [
        "# 十个方向的复现进度 · 12.12_v1",
        "",
        "所有方向仍缺必要的原任务验收。五种子 dev 与锁定 test 均未启动，配对差值、置信区间、校正 p 值与消融结论均不可用。没有足够依据给出前四名或投稿成熟度分值。",
        "",
        "查看 [复现对照](REPRODUCTION_REPORT.md)、[后续审计](NEXT_STEP_AUDIT.md) 和 [v0 历史总表](SUMMARY_REPORT_v0.md)。v0 的三种子结果不进入新比较。",
        "",
    ]
    master = []
    audit_doc = [
        "# 后续实验与证明缺口",
        "",
        "优先确认 LongMemEval 的评测分母与作者代码版本，补齐原任务和权重。自研方法仍停留在验证前。下列研究设计没有用测试数据选参。",
        "",
    ]
    designs = yaml.safe_load((EVIDENCE / "designs.yaml").read_text())
    for key, (track, folder, risk, design, proof) in hypotheses().items():
        proposal = designs[key]
        entries = [r for r in info if key in r["directions"]]
        blocked = [r["method"] for r in entries if r["status"] not in PASS]
        status = "BLOCKED" if blocked else "PENDING"
        h = historical(folder)
        cfg = load(ROOT / folder / "results/metrics.json")["config"]
        record = dict(
            direction=folder,
            status=status,
            stage="reproduction",
            seeds=list(SEEDS),
            baselines={r["key"]: r["status"] for r in entries},
            dev=None,
            test=None,
            paired=None,
            ablations=None,
            stress_test=None,
            history_v0=h,
            original_task={
                r["key"]: {
                    k: r.get(k)
                    for k in (
                        "status",
                        "metric",
                        "target",
                        "value",
                        "difference",
                        "artifact",
                        "artifact_sha256",
                    )
                }
                for r in entries
            },
            supplemental=controls if key == "09" else {},
        )
        yield (
            ROOT / folder / "results/metrics_v1.json",
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        )
        result_dir = ROOT / folder / "results"
        for filename, field in [("ablations", "ablations"), ("stress_test", "axes")]:
            spec = dict(
                status=status,
                stage="design_only",
                blocking_baselines=blocked,
                planned=proposal[field],
                observations=None,
                statistics=None,
            )
            yield (
                result_dir / f"{filename}_v1.json",
                json.dumps(spec, indent=2, ensure_ascii=False) + "\n",
            )
        config = dict(
            direction=key,
            stage="design_only",
            seeds=list(SEEDS),
            split_unit=proposal["group"],
            outcome=proposal["outcome"],
            axes=proposal["axes"],
            ablations=proposal["ablations"],
            required_baselines=[r["key"] for r in entries],
        )
        yield (
            ROOT / folder / "config_v1.json",
            json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        )
        log = [
            f"# {folder} · 复现及优化记录",
            "",
            proposal["audit"],
            "",
            "## 原任务核验",
            "",
        ]
        log += table(
            ["方法", "状态", "证据或限制"],
            [
                (
                    r["method"],
                    r["status"],
                    ("[实测](../../" + r["artifact"] + ")")
                    if r["artifact"]
                    else r["limitation"] or "等待完整评测",
                )
                for r in entries
            ],
        )
        log += [
            "## 自研方法",
            "",
            "未调参，未评估独立测试集。预定消融与压力条件分别见 [组件清单](ablations_v1.json) 和 [条件清单](stress_test_v1.json)。",
            "",
            "## 后续工作",
            "",
            proposal["next"],
        ]
        yield result_dir / "optimization_log_v1.md", "\n".join(log) + "\n"
        master.append(
            (
                f"[{folder}]({folder}/REPORT_v1.md)",
                track,
                cfg["grade"] + " → —",
                f"{sum(r['status'] in PASS for r in entries)}/{len(entries)}",
                status,
                "未运行",
                "未验证",
                "保留 HARD STOP" if track[0] == "C" else "未评定",
            )
        )
        partial = [
            f"## {track} · {folder}",
            "",
            risk,
            "",
            "**待验证的设计**",
            "",
            "" + design,
            "",
            "**理论范围**",
            "",
            proof,
            "",
            "**下一步**",
            "",
            proposal["next"],
            "",
        ]
        if h:
            partial += ["### 历史复核", "", "以下仅复算 v0 已保存的三种子均值。", ""]
            partial += table(
                ["数据划分与方法", *next(iter(h.values())).keys()],
                [(k, *map(number, v.values())) for k, v in h.items()],
            )
        audit_doc += partial
        body = [
            f"# {folder} · 12.12_v1",
            "",
            f"**{status}**　缺少通过验收的必要基线。自研训练、锁定测试、消融和压力实验均未启动。",
            "",
            "[总清单](../REPRODUCTION_REPORT.md) · [本方向记录](results/metrics_v1.json) · [v0 报告](REPORT.md) · [优化记录](results/optimization_log_v1.md) · [设计](config_v1.json)",
            "",
        ]
        body += table(
            ["原任务基线", "状态", "本机指标", "范围或缺口"],
            [
                (
                    r["method"],
                    r["status"],
                    number(r["value"]),
                    r["limitation"]
                    or ("原任务通过" if r["status"] in PASS else "待运行"),
                )
                for r in entries
            ],
        )
        yield ROOT / folder / "REPORT_v1.md", "\n".join(body + partial) + "\n"
    summary += table(
        ["方向", "顺序", "证据", "基线通过", "阶段", "五种子", "消融及预算", "成熟度"],
        master,
    )
    yield ROOT / "SUMMARY_REPORT.md", "\n".join(summary) + "\n"
    yield ROOT / "NEXT_STEP_AUDIT.md", "\n".join(audit_doc) + "\n"


def audit(write=False):
    for path, content in reports():
        if (ROOT / "historical_v1").is_dir() and path.parent != EVIDENCE and path.name != "REPRODUCTION_REPORT.md":
            path = ROOT / "historical_v1" / path.relative_to(ROOT)
        content = content.rstrip() + "\n"
        if write:
            path.write_text(content)
        elif not path.is_file() or path.read_text() != content:
            raise ValueError(f"Report drift: {path}")
    print("Reports generated" if write else "Reports and raw evidence agree")


if __name__ == "__main__":
    audit(write=True)
    audit()
