"""BrainDecoding 的稳定命令行入口。"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

from braindecoding.protocols import (
    discover_runnable_experiment_configs,
    resolve_selector,
)
from braindecoding.config import PROJECT_ROOT
from braindecoding.experiment import (
    run_directory,
    warm_start_checkpoint,
)
from braindecoding.protocols import (
    discover_protocols,
    protocol_status,
    repository_path,
    resolve_protocol,
)

MEG_DATASET_CHOICES: tuple[str, ...] = (
    "pallier2025",
    "pallier2025_full",
    "pallier2025_read",
    "libribrain100",
    "armeni2022",
    "broderick2018",
    "lpphk",
)
DEFAULT_DATASET: str = "pallier2025"


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _run_status(record: dict) -> dict:
    """只读判断一个 canonical run 当前处于什么状态。"""
    config = record["raw_config"]
    output = run_directory(config)
    manifest = _read_json(output / "run_manifest.json")
    diagnostic = _read_json(output / "implementation_diagnostic.json")
    dependency = warm_start_checkpoint(config)
    if diagnostic is not None and diagnostic.get("status") == "implementation_diagnostic":
        status = "implementation_diagnostic"
    elif manifest is not None:
        status = manifest.get("status")
        if status not in {"running", "failed", "completed"}:
            status = "failed"
    elif output.exists():
        status = "failed"
    elif dependency is not None and not dependency.is_file():
        status = "waiting_for_upstream"
    else:
        status = "not_started"
    return {
        "status": status,
        "run_path": output,
        "manifest": manifest,
        "diagnostic": diagnostic,
        "dependency": dependency,
        "best_checkpoint": output / "best.pt",
        "validation": output / "evaluation" / "val.json",
        "audit": output / "audits" / "validation" / "summary.json",
    }


def _legacy_notice() -> None:
    print("历史配置查询：这些配置不属于当前默认实验列表，旧执行入口已停用。", file=sys.stderr)


def _print_list(legacy: bool = False) -> int:
    if not legacy:
        print("protocol                            role       datasets                               recorded status")
        for record in discover_protocols():
            states = " ".join(
                f"{state['name']}={state['status']}" for state in protocol_status(record)
            )
            print(
                f"{record['id']:<35} {record['role']:<10} "
                f"{','.join(record['datasets']):<38} {states}"
            )
        return 0
    _legacy_notice()
    print("dataset                         subject scope  experiment    status")
    for record in discover_runnable_experiment_configs():
        identity = record["identity"]
        status = _run_status(record)["status"]
        print(
            f"{identity['dataset']:<31} "
            f"{identity['subject_scope']:<14} "
            f"{identity['experiment_id']:<13} {status}"
        )
    return 0


def _show_protocol(identifier: str, resolved: bool = False) -> int:
    record = resolve_protocol(identifier)
    if resolved:
        print(yaml.safe_dump(record, allow_unicode=True, sort_keys=False))
        return 0
    print(f"protocol: {record['id']}")
    print(f"title: {record['title']}")
    print(f"role: {record['role']}")
    print(f"datasets: {', '.join(record['datasets'])}")
    print(f"document: {repository_path(record['protocol'])}")
    print(f"config: {repository_path(record['config'])}")
    for command in record["entrypoints"]:
        print(f"entrypoint help: {command}")
    for relative in record.get("manifests", []) + record.get("related_protocols", []):
        print(f"frozen reference: {repository_path(relative)}")
    for relative in record["reports"]:
        print(f"report: {repository_path(relative)}")
    return 0


def _retired_execution(command: str, identifier: str | None = None) -> int:
    print(f"通用执行入口已停用：brain-decoding {command}。", file=sys.stderr)
    print("请按当前协议使用专用入口；不会启动训练、评价或审计。", file=sys.stderr)
    if identifier and "/" not in identifier:
        record = resolve_protocol(identifier)
        for entrypoint in record["entrypoints"]:
            print(f"  {entrypoint}", file=sys.stderr)
    else:
        print("  brain-decoding list", file=sys.stderr)
        print("  brain-decoding show local_context_decoding_protocol", file=sys.stderr)
    return 2


def _task_modules(dataset: str):
    """返回统一 MEG 任务辅助模块（已移除旧 tasks/word_decoding/ 子包）。"""
    from braindecoding.training import meg_word_task

    if dataset in {
        "pallier2025",
        "pallier2025_full",
        "pallier2025_read",
        "libribrain100",
        "armeni2022",
        "broderick2018",
        "lpphk",
    }:
        return meg_word_task, None
    raise ValueError(f"当前 CLI 不支持数据集：{dataset}")


def _load_task_config(record: dict) -> tuple[dict, object, object]:
    train, evaluate = _task_modules(record["identity"]["dataset"])
    return train.load_config(record["config_path"]), train, evaluate


def _derived_status(dataset: str) -> str:
    manifest = _read_json(PROJECT_ROOT / "derived" / dataset / "manifest.json")
    return manifest.get("status", "missing") if manifest else "missing"


def _show(selector: str, resolved: bool) -> int:
    if "/" not in selector:
        return _show_protocol(selector, resolved)
    _legacy_notice()
    record = resolve_selector(selector)
    config, _, _ = _load_task_config(record)
    if resolved:
        print(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        return 0
    identity = record["identity"]
    dataset = config["dataset"]
    training = config["training"]
    model = config["model"]
    budget = (
        f"{training['max_updates']} updates"
        if training.get("max_updates") is not None
        else f"{training['epochs']} epochs"
    )
    dependency = warm_start_checkpoint(config)
    print(f"identity: {record['selector']}")
    print(f"subjects: {', '.join(map(str, dataset.get('subjects', ())))}")
    print(f"derived status: {_derived_status(identity['dataset'])}")
    print(
        "window: "
        f"{dataset.get('window_start_offset_seconds', 0.0)} + "
        f"{dataset.get('window_seconds')} seconds"
    )
    print(
        "model: "
        f"use_transformer={model.get('use_transformer')}, "
        f"context_mode={model.get('context_mode')}"
    )
    print(f"training budget: {budget}")
    print(f"seed: {identity['seed']}")
    print(f"output: {run_directory(config)}")
    print(f"dependency: {dependency if dependency is not None else 'none'}")
    return 0


def _preflight(selector: str) -> int:
    if "/" not in selector:
        resolve_protocol(selector)
        raise ValueError(
            "当前协议的来源与运行检查由专用入口执行；"
            f"请先查看 brain-decoding show {selector}。"
        )
    _legacy_notice()
    from braindecoding.training.environment_preflight import build_preflight_report

    record = resolve_selector(selector)
    report = build_preflight_report(config_paths=(record["relative_config"],))
    item = next(
        value for value in report["experiments"] if value["config"] == record["relative_config"]
    )
    print(json.dumps(item, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if item["ready"] in {True, "waiting_for_upstream"} else 1


def _print_protocol_status(identifier: str | None) -> int:
    records = [resolve_protocol(identifier)] if identifier else discover_protocols()
    print("保存的状态快照；不检查进程存活，也不据此确认完整结果。")
    for record in records:
        print(f"{record['id']}:")
        for state in protocol_status(record):
            print(f"  {state['name']}: {state['status']}")
            if identifier:
                print(f"    source: {state['path'] or 'not_recorded'}")
                snapshot = state["snapshot"] or {}
                for key in ("stage", "current", "completed_stages", "total_stages",
                            "completed_segment_seed_units", "total_segment_seed_units",
                            "updated_unix", "pause_reason", "worker_exited"):
                    if key in snapshot:
                        value = json.dumps(snapshot[key], ensure_ascii=False)
                        print(f"    {key}: {value}")
                if state.get("error"):
                    print(f"    error: {state['error']}")
    return 0


def _print_status(selector: str | None, legacy: bool = False) -> int:
    if not legacy and (not selector or "/" not in selector):
        return _print_protocol_status(selector)
    if selector and "/" not in selector:
        raise ValueError("--legacy 查询需要 dataset/subject_scope/experiment_id。")
    _legacy_notice()
    records = (
        [resolve_selector(selector)]
        if selector
        else discover_runnable_experiment_configs()
    )
    for record in records:
        state = _run_status(record)
        print(f"{record['selector']}: {state['status']}")
        if selector:
            print(f"  run path: {state['run_path']}")
            print(f"  best checkpoint: {'present' if state['best_checkpoint'].is_file() else 'missing'}")
            print(f"  validation: {'present' if state['validation'].is_file() else 'not_run'}")
            print(f"  audit: {'present' if state['audit'].is_file() else 'not_run'}")
            print("  test: locked_not_evaluated")
            if state["diagnostic"] is not None:
                print(f"  diagnostic reason: {state['diagnostic'].get('reason')}")
    return 0


def _data_check(dataset: str) -> int:
    from braindecoding.data.dataset_builder import check_dataset

    print(json.dumps(check_dataset(dataset), ensure_ascii=False, indent=2))
    return 0


def _data_build(args) -> int:
    datasets = {dataset for record in discover_protocols() for dataset in record["datasets"]}
    if args.dataset not in datasets:
        raise ValueError(
            f"历史数据集的构建入口已停用：{args.dataset}。"
            f"当前数据集：{', '.join(sorted(datasets))}。"
        )
    from braindecoding.data.dataset_builder import build_dataset

    selected = args.events or args.signals or args.text or args.all
    result = build_dataset(
        args.dataset,
        events=args.events or not selected or args.all,
        signals=args.signals or not selected or args.all,
        text=args.text or not selected or args.all,
        force=args.force,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _report(args) -> int:
    """只读取已保存评估 JSON/目录（0秒重打报表与重绘图表），或显示协议/历史运行报告。"""
    target_input = getattr(args, "input_path", None) or getattr(args, "experiment", None)
    has_workflow_locator = any(
        getattr(args, k, None) is not None
        for k in ("dataset", "exp_tag", "stage", "config")
    )
    if target_input is None and has_workflow_locator:
        from braindecoding.training.workflow_runner import (
            build_workflow_config,
            workflow_output_directory,
        )

        seed_list = _resolve_seed_list(args)
        ds_arg = getattr(args, "dataset", None) or "pallier2025"
        st_arg = getattr(args, "stage", None) or "word"
        sp_arg = getattr(args, "split", None) or "test"
        cfg, subset_spec = build_workflow_config(
            ds_arg,
            stage=st_arg,
            seed=seed_list[0],
            subject=getattr(args, "subject", "all"),
            num_subjects=getattr(args, "num_subjects", None),
            subjects=getattr(args, "subjects", None),
            exp_tag=getattr(args, "exp_tag", None),
            word_exp_tag=getattr(args, "word_exp_tag", None),
            config_path=getattr(args, "config", None),
        )
        seed0_dir = workflow_output_directory(
            subset_spec["dataset"],
            cfg["workflow"]["stage"],
            subset_spec["subset_tag"],
            seed_list[0],
            mode="train",
            exp_tag=cfg["workflow"].get("exp_tag"),
        )
        outer_dir = seed0_dir.parent
        multi_json = outer_dir / f"multi_seed_evaluation_{sp_arg}.json"
        single_json = seed0_dir / f"evaluation_{sp_arg}.json"
        if len(seed_list) == 1 and single_json.is_file() and not multi_json.is_file():
            target_input = str(single_json)
        elif multi_json.is_file():
            target_input = str(multi_json)
        else:
            target_input = str(multi_json)

    if target_input is None:
        raise ValueError("请通过 --input <path>、位置参数或 --dataset/--exp-tag/--stage 指定评估 JSON 文件、运行目录或协议名称。")

    candidate_path = Path(target_input)
    if (
        getattr(args, "input_path", None) is not None
        or has_workflow_locator
        or candidate_path.exists()
    ):
        if candidate_path.is_file() and candidate_path.suffix.lower() == ".json":
            payload = json.loads(candidate_path.read_text(encoding="utf-8"))
            print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
            return 0
        raise FileNotFoundError(f"未找到评估 JSON 文件：{candidate_path}")

    selector = str(target_input)
    write = bool(getattr(args, "write", False))
    if "/" not in selector:
        record = resolve_protocol(selector)
        if write:
            raise ValueError("当前协议报告由专用生成器维护；请按对应冻结协议操作。")
        for relative in record["reports"]:
            path = repository_path(relative)
            print(f"{'present' if path.exists() else 'not_recorded'}: {path}")
        return 0
    _legacy_notice()
    from braindecoding.results import render_run_report, write_run_report

    record = resolve_selector(selector)
    config, _, _ = _load_task_config(record)
    markdown = render_run_report(config)
    print(markdown)
    if write:
        print(f"已写入：{write_run_report(config)}")
    return 0


def _parse_seed_argument(raw: str | int | list[int] | tuple[int, ...]) -> int | list[int]:
    """解析单种子（返回 int）或逗号/空格分隔的多种子（返回 list[int]）。"""
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw < 0:
            raise argparse.ArgumentTypeError(f"随机种子必须是非负整数：{raw}")
        return int(raw)
    if isinstance(raw, (list, tuple)):
        parts = [str(item).strip() for item in raw if str(item).strip()]
    else:
        text = str(raw).strip().strip("[]()")
        parts = [p.strip() for p in re.split(r"[,\s]+", text) if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError(f"无效的随机种子参数：{raw!r}")
    seeds: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"无效的随机种子 {part!r}（来自 {raw!r}）"
            ) from exc
        if val < 0:
            raise argparse.ArgumentTypeError(f"随机种子必须是非负整数：{val}")
        if val not in seeds:
            seeds.append(val)
    return seeds[0] if len(seeds) == 1 else seeds


def _resolve_seed_list(args) -> list[int]:
    """将 CLI 解析后的 seed 参数统一展开为非空 int 列表。"""
    raw = getattr(args, "seed", 0)
    parsed = _parse_seed_argument(raw if raw is not None else 0)
    return [parsed] if isinstance(parsed, int) else list(parsed)


def _add_subject_subset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--subject",
        default="all",
        help="受试者选择：'all' 或单个受试者 ID（如 sub-01）",
    )
    parser.add_argument(
        "--num-subjects",
        type=int,
        default=None,
        help="按标准顺序自动选取前 N 个有效受试者",
    )
    parser.add_argument(
        "--subjects",
        default=None,
        help="逗号分隔的受试者列表（如 sub-01,sub-02）",
    )


def _add_training_workflow_args(
    parser: argparse.ArgumentParser, *, default_epochs: int | None = None
) -> None:
    parser._negative_number_matcher = re.compile(
        r"^-\d+(?:\.\d+)?(?:,\s*[+-]?\d+(?:\.\d+)?)*$"
    )
    parser.add_argument(
        "--config",
        "-c",
        dest="config",
        default=None,
        help="YAML 配置文件路径（如 configs/training/pallier2025_word_encoder.yaml）",
    )
    parser.add_argument(
        "--dataset",
        choices=MEG_DATASET_CHOICES,
        default=None,
        help="目标 MEG 数据集（指定 --config 时自动从 YAML 读取；未指定时默认 pallier2025）",
    )
    parser.add_argument(
        "--stage",
        choices=(
            "word",
            "context",
            "revision",
            "prefix_revision",
            "1",
            "2.1",
            "2.2",
            "2.3",
            "stage1",
            "stage2.1",
            "stage2.2",
            "stage2.3",
        ),
        default=None,
        help="训练阶段：word/1（阶段1：单窗脑编码器）、context/2.1（阶段2.1：脑编码器+16层Transformer）、revision/2.2（阶段2.2：16层对称局部窗口滚动修订）或 prefix_revision/2.3（阶段2.3：16层全历史前缀滚动修订）",
    )
    parser.add_argument(
        "--seed",
        "--seeds",
        dest="seed",
        type=_parse_seed_argument,
        default=0,
        help="随机种子：支持单种子（如 0）或逗号分隔的多种子列表（如 0,1,2；默认：0）",
    )
    _add_subject_subset_args(parser)
    parser.add_argument(
        "--epochs",
        type=int,
        default=default_epochs,
        help="训练轮数（smoke 默认 2，train 默认从 YAML 读取）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="可选覆写训练批大小（默认从 YAML 读取，L4 GPU 默认为 256）",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=None,
        help="可选覆写验证与检索批大小（默认从 YAML 读取，L4 GPU 默认为 512）",
    )
    parser.add_argument(
        "--learning-rate",
        "--lr",
        dest="learning_rate",
        type=float,
        default=None,
        help="可选覆写初始学习率（默认从 YAML 读取，bs>=256 默认为 4e-4）",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader 工作进程数（默认 0 使用进程内缓存零拷贝）",
    )
    parser.add_argument(
        "--precision",
        default=None,
        choices=("bf16-mixed", "fp16-mixed", "fp16", "fp32"),
        help="混合精度模式（默认从 YAML 读取或使用 bf16-mixed）",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=None,
        help="可选切换单字神经信号窗口长度（秒，如 0.5、1.0、1.25、1.5、2.0；默认从 YAML 读取，标准为 1.0 秒 = 50 采样点 @ 50Hz）",
    )
    parser.add_argument(
        "--window-start-offset-seconds",
        type=float,
        default=None,
        help="可选切换相对词起始时刻的窗口起点偏移（秒，默认 0.0）",
    )
    parser.add_argument(
        "--require-cache",
        action="store_true",
        help="要求必须命中预处理特征缓存，缺失时立即报错（禁止在 GPU 上现场重算原始数据）",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="断点续训策略：'auto' 自动从 last.ckpt 恢复，或传入具体检查点路径",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="可选显式指定输出目录（默认按数据集/实验标签/阶段/受试者子集自动隔离）",
    )
    parser.add_argument(
        "--exp-tag",
        default=None,
        help="可选超参数实验标签（如 lr1e-4_bs128），输出路径为 <results_dir>/<dataset>/<exp_tag>/<stage>/...",
    )
    parser.add_argument(
        "--word-exp-tag",
        default=None,
        help="context (2.1) / revision (2.2) 阶段可选指定从哪个阶段 1 实验标签加载 word 检查点（如 lr1e-4_bs128；填 default 加载根目录 word）",
    )
    parser.add_argument(
        "--word-checkpoint",
        default=None,
        help="context (2.1) / revision (2.2) 阶段可选显式指定预训练 word 检查点路径",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="可选限制训练事件行数上限（用于超快冒烟联调）",
    )
    parser.add_argument(
        "--max-val-rows",
        type=int,
        default=None,
        help="可选限制验证事件行数上限（用于超快冒烟联调）",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖已完成的同子集实验输出目录",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="禁用 tqdm 实时进度条（仅输出每轮汇总表格）",
    )
    parser.add_argument(
        "--siamese-debiased",
        dest="siamese_debiased",
        action="store_true",
        default=None,
        help="启用孪生共模抵消（Siamese Common-Mode Rejection）+ 错位零化正则（Shift-Null Regularization）与冻结 CNN 特征预提取极速训练",
    )
    parser.add_argument(
        "--no-siamese-debiased",
        dest="siamese_debiased",
        action="store_false",
        help="显式关闭 YAML 中启用的孪生错位分支与去偏正则（配合 preextract_frozen_cnn=true 执行纯 Clean 冻结 CNN 单变量消融）",
    )
    parser.add_argument(
        "--debias-mode",
        choices=("null_space", "amortized_timing", "legacy_siamese"),
        default=None,
        help="统一因果去偏训练模式：null_space（档位 A：零空间能量惩罚 + 跨视界欧氏稳定）、amortized_timing（档位 B：零神经输入摊销式时序偏置头蒸馏）或 legacy_siamese（旧版双 eta 孪生扣除）",
    )
    parser.add_argument(
        "--shift-mode",
        choices=("preroll", "deterministic_circular"),
        default=None,
        help="时间错位采样模式：preroll（受试者只读 train 尾部因果校准缓冲区，严格零回绕）或 deterministic_circular（旧版记录内圆周移位）",
    )
    parser.add_argument(
        "--preroll-seconds",
        type=float,
        default=None,
        help="Pre-Roll 因果校准缓冲区秒数（默认：45.0）",
    )
    parser.add_argument(
        "--eta-train",
        "--eta-0",
        dest="eta_train",
        type=float,
        default=None,
        help="孪生共模扣除基线权重 eta_0 / eta_train（如 0.50 或 0.80；传入时自动启用孪生去偏训练）",
    )
    parser.add_argument(
        "--eta-delta",
        "--eta-delta-train",
        dest="eta_delta",
        type=float,
        default=None,
        help="前缀解耦的跨状态差分共模扣除权重 eta_delta（如 0.80；专门抑制 K1/K2 相对 K0 暴露的时长偏置）",
    )
    parser.add_argument(
        "--lambda-null",
        type=float,
        default=None,
        help="错位词表零空间正则系数 lambda_null（null_space 推荐 0.15，legacy_siamese 推荐 10.0）",
    )
    parser.add_argument(
        "--lambda-delta",
        type=float,
        default=None,
        help="欧氏跨视界错位稳定项系数 lambda_delta（null_space 推荐 0.15）",
    )
    parser.add_argument(
        "--lambda-delta-null",
        type=float,
        default=None,
        help="跨状态错位跳变零化正则系数 lambda_delta_null（如 15.0；专门锁死 K0->K1/K2 接入未来窗口引入的错位跳变）",
    )
    parser.add_argument(
        "--lambda-distill",
        type=float,
        default=None,
        help="摊销式时序偏置头蒸馏系数 lambda_distill（amortized_timing 默认 1.0）",
    )
    parser.add_argument(
        "--beta-delta-cm",
        "--beta-delta",
        dest="beta_delta_cm",
        type=float,
        default=None,
        help="跨状态错位跳变零化中全维共模漂移范数的权重 beta_delta_cm（默认 0.50）",
    )
    parser.add_argument(
        "--shifts-per-step",
        type=int,
        default=None,
        help="每个训练步从错位池中随机抽取的同构错位分支数量 M（如 1、2、4 或 6）",
    )
    parser.add_argument(
        "--null-space-coherent-mean",
        dest="null_space_coherent_mean",
        action="store_true",
        default=None,
        help="在 null_space 模式下先对 M 路 Pre-Roll 错位分支求相干均值再施以零空间惩罚（保留相干时序捷径并使单次真实神经方差梯度衰减 M 倍）",
    )
    parser.add_argument(
        "--no-null-space-coherent-mean",
        dest="null_space_coherent_mean",
        action="store_false",
        help="关闭 null_space 相干均值，退回逐分支独立零空间惩罚",
    )
    parser.add_argument(
        "--null-space-vocab-freq-alpha",
        type=float,
        default=None,
        help="零空间词表中心化的训练集词频幂次权重 alpha（0.0=均匀词型，0.5=平方根平滑，1.0=与训练词频测度 1:1 对齐）",
    )
    parser.add_argument(
        "--preextract-frozen-cnn",
        action="store_true",
        default=None,
        help="在 Stage 2.1/2.2/2.3 冻结 CNN 训练启动前一次性预提取并缓存 Stage-1 CNN 特征，将单轮训练提速 5-8 倍",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        default=False,
        help="跳过 Stage-1 词编码器热启动并将 freeze_brain_encoder_epochs 置 0，从随机初始化端到端联合训练 CNN + Transformer（第 2 章第 2 组对照）",
    )
    parser.add_argument(
        "--synthetic-timing",
        choices=("shared", "independent"),
        default=None,
        help="启用与刺激无关的 50 Hz 合成平滑脉冲流对照（shared=联合合成信号 / independent=独立合成信号；不读取真实 MEG，仅保留真实词起始间隔）",
    )


def _add_evaluation_workflow_args(parser: argparse.ArgumentParser) -> None:
    parser._negative_number_matcher = re.compile(
        r"^-\d+(?:\.\d+)?(?:,\s*[+-]?\d+(?:\.\d+)?)*$"
    )
    parser.add_argument(
        "--config",
        "-c",
        dest="config",
        default=None,
        help="YAML 配置文件路径（如 configs/training/pallier2025_context_transformer.yaml）",
    )
    parser.add_argument(
        "--dataset",
        choices=MEG_DATASET_CHOICES,
        default=None,
        help="目标 MEG 数据集（指定 --config 时自动从 YAML 读取；未指定时默认 pallier2025）",
    )
    parser.add_argument(
        "--stage",
        choices=(
            "word",
            "context",
            "revision",
            "prefix_revision",
            "1",
            "2.1",
            "2.2",
            "2.3",
            "stage1",
            "stage2.1",
            "stage2.2",
            "stage2.3",
        ),
        default=None,
        help="要评估的阶段：word/1、context/2.1、revision/2.2 或 prefix_revision/2.3",
    )
    parser.add_argument(
        "--all-stages",
        action="store_true",
        help="自动扫描并评估当前数据集/受试者子集下已训练完成的全部阶段（word / context / revision）并生成多阶段对比图",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="评估划分：val（验证集）或 test（留出测试集）",
    )
    parser.add_argument(
        "--seed",
        "--seeds",
        dest="seed",
        type=_parse_seed_argument,
        default=0,
        help="随机种子：支持单种子（如 0）或逗号分隔的多种子列表（如 0,1,2；默认：0）",
    )
    _add_subject_subset_args(parser)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="可选显式指定待评估的 best.ckpt / best.pt 路径",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="可选显式指定评估结果与图表输出目录",
    )
    parser.add_argument(
        "--eval-subdir",
        default=None,
        help="可选评估产物隔离子目录名（如 causal_fast_audit）：只读加载原目录检查点，将评估 JSON/图表/缓存写入 <exp_tag>/<eval_subdir>/<stage>/...，避免覆盖已有结果",
    )
    parser.add_argument(
        "--exp-tag",
        default=None,
        help="可选超参数实验标签（如 lr1e-4_bs128），自动定位 <results_dir>/<dataset>/<exp_tag>/<stage>/...",
    )
    parser.add_argument(
        "--word-exp-tag",
        default=None,
        help="跨阶段对比评估时可选指定阶段 1 (word) 所在的实验标签（如 lr1e-4_bs128；填 default 定位根目录 word）",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=None,
        help="评估前向批大小（默认从 YAML 读取，L4 GPU 默认为 512）",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader 工作进程数（默认 0）",
    )
    parser.add_argument(
        "--precision",
        default=None,
        choices=("bf16-mixed", "fp16-mixed", "fp16", "fp32"),
        help="混合精度模式（默认 bf16-mixed）",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=None,
        help="可选覆写评估时切取的单字神经信号窗口长度（秒；未指定时自动沿用检查点或 YAML 配置）",
    )
    parser.add_argument(
        "--window-start-offset-seconds",
        type=float,
        default=None,
        help="可选覆写相对词起始时刻的窗口起点偏移（秒；未指定时自动沿用检查点或 YAML 配置）",
    )
    parser.add_argument(
        "--require-cache",
        action="store_true",
        help="要求必须命中预处理特征缓存，缺失时立即报错",
    )
    parser.add_argument(
        "--control-config",
        default=None,
        help="可选传入独立解耦的负对照 YAML 配置（如 configs/controls/temporal_shift/temporal_shift_control.yaml）",
    )
    parser.add_argument(
        "--shift-seconds",
        default=None,
        help="可选逗号分隔的时间错位秒数列表（如 -10,-20,-30,-40 或 none/off 表示 M_eval=0），以错位信号作为词级检索负对照",
    )
    parser.add_argument(
        "--shift-mode",
        choices=("preroll", "deterministic_circular"),
        default=None,
        help="时间错位负对照采样模式：preroll（受试者只读 train 尾部校准缓冲区，严格零回绕）或 deterministic_circular",
    )
    parser.add_argument(
        "--preroll-seconds",
        type=float,
        default=None,
        help="Pre-Roll 因果校准缓冲区秒数（默认：45.0）",
    )
    parser.add_argument(
        "--zero-signal-control",
        action="store_true",
        help="同时评估全零脑磁/脑电信号负对照（Zero-Signal Control）",
    )
    parser.add_argument(
        "--subtraction-etas",
        default=None,
        help="共模扣除（Common-Mode Subtraction）权重列表（如 0.5 或 0.5,0.8,1.0）",
    )
    parser.add_argument(
        "--cms-mode",
        choices=("leave_one_out", "causal_ema", "pos_causal_ema", "pos_causal_cms"),
        default=None,
        help="共模扣除模式：pos_causal_ema（句内位置分桶在线因果 EMA，M_eval=0）、causal_ema（全局在线因果 EMA）或 leave_one_out（留一法多错位背景）",
    )
    parser.add_argument(
        "--cms-ema-decay",
        type=float,
        default=None,
        help="因果 EMA 共模扣除的指数衰减率 alpha（默认：0.99）",
    )
    parser.add_argument(
        "--control-method",
        default=None,
        help="显式指定多种子负对照汇总使用的一个或多个控制/去偏方法（支持逗号或分号分隔多方法及 all，如 raw,cms:eta=0.8,subspace:K=8,eta=0.8,gate=off,subspace:best_clean）",
    )
    parser.add_argument(
        "--control-metric",
        default=None,
        help="显式指定多种子负对照汇总同时输出与选优的一个或多个主评估指标（支持逗号分隔多指标及 all，如 vocab50_macro_top10,vocab50_macro_top1,full_vocab_macro_top10,k2_vocab50_macro_top10）",
    )
    parser.add_argument(
        "--common-horizon-delay",
        type=int,
        default=None,
        help="可选：将评估事件严格过滤为在当前 runtime_context_uid（或 recording_id+context_id）内至少拥有 D 个未来词（例如 D=2 对齐 K2 视界 N=14,590 / 7,440 queries）的同交集子集，若已有 subspace .pt 缓存则 0 秒免前向重算并独立导出 common_subset_* 产物",
    )
    parser.add_argument(
        "--max-eval-rows",
        type=int,
        default=None,
        help="可选限制评估事件行数上限（用于快速联调）",
    )
    parser.add_argument(
        "--synthetic-timing",
        choices=("shared", "independent"),
        default=None,
        help="在 50 Hz 合成平滑脉冲流对照上执行评估（未传时若检查点由合成流训练则自动继承）",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="禁用可视化图表生成",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="禁用 tqdm 实时进度条",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="在终端打印完整宽表诊断拆解（默认输出紧凑单屏 <= 86 列 Executive Summary）",
    )


def _workflow_cache(args) -> int:
    from braindecoding.training.workflow_runner import run_cache_workflow

    dataset = args.dataset
    if dataset is None and args.config is None:
        dataset = DEFAULT_DATASET
    report = run_cache_workflow(
        dataset,
        subject=args.subject,
        num_subjects=args.num_subjects,
        subjects=args.subjects,
        include_test=args.include_test,
        force=args.force,
        config_path=args.config,
        pnpl_root=getattr(args, "pnpl_root", None),
        split_policy=getattr(args, "split_policy", None),
        corpus=getattr(args, "corpus", None),
        sessions=getattr(args, "sessions", None),
        runs=getattr(args, "runs", None),
        tasks=getattr(args, "tasks", None),
        include_run_keys=getattr(args, "include_run_key", None),
        exclude_run_keys=getattr(args, "exclude_run_key", None),
        download=not bool(getattr(args, "no_download", False)),
        cleanup_raw=bool(getattr(args, "cleanup_raw", False)),
        mne_n_jobs=int(getattr(args, "mne_n_jobs", 1)),
        show_progress=not bool(getattr(args, "no_progress", False)),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _workflow_train(args, *, mode: str) -> int:
    from braindecoding.training.workflow_runner import run_training_workflow

    dataset = args.dataset
    if dataset is None and args.config is None:
        dataset = DEFAULT_DATASET
    seed_list = _resolve_seed_list(args)
    for idx, seed_val in enumerate(seed_list):
        if len(seed_list) > 1:
            print(
                f"\n{'#' * 96}\n"
                f" [Multi-Seed Training {idx + 1}/{len(seed_list)}] Running seed={seed_val} (all seeds: {seed_list})\n"
                f"{'#' * 96}",
                flush=True,
            )
        run_training_workflow(
            dataset,
            stage=args.stage,
            seed=seed_val,
            subject=args.subject,
            num_subjects=args.num_subjects,
            subjects=args.subjects,
            epochs=args.epochs,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            learning_rate=args.learning_rate,
            num_workers=args.num_workers,
            precision=args.precision,
            window_seconds=getattr(args, "window_seconds", None),
            window_start_offset_seconds=getattr(
                args, "window_start_offset_seconds", None
            ),
            require_cache=args.require_cache,
            resume=args.resume,
            mode=mode,
            output_dir=args.output_dir if len(seed_list) == 1 else None,
            exp_tag=getattr(args, "exp_tag", None),
            word_exp_tag=getattr(args, "word_exp_tag", None),
            word_checkpoint=args.word_checkpoint,
            max_train_rows=args.max_train_rows,
            max_val_rows=args.max_val_rows,
            overwrite=args.overwrite,
            show_progress=not bool(getattr(args, "no_progress", False)),
            config_path=args.config,
            siamese_debiased=getattr(args, "siamese_debiased", None),
            debias_mode=getattr(args, "debias_mode", None),
            shift_mode=getattr(args, "shift_mode", None),
            preroll_seconds=getattr(args, "preroll_seconds", None),
            eta_train=getattr(args, "eta_train", None),
            eta_delta=getattr(args, "eta_delta", None),
            lambda_null=getattr(args, "lambda_null", None),
            lambda_delta=getattr(args, "lambda_delta", None),
            lambda_delta_null=getattr(args, "lambda_delta_null", None),
            lambda_distill=getattr(args, "lambda_distill", None),
            beta_delta_cm=getattr(args, "beta_delta_cm", None),
            shifts_per_step=getattr(args, "shifts_per_step", None),
            preextract_frozen_cnn=getattr(args, "preextract_frozen_cnn", None),
            null_space_coherent_mean=getattr(args, "null_space_coherent_mean", None),
            null_space_vocab_freq_alpha=getattr(args, "null_space_vocab_freq_alpha", None),
            from_scratch=bool(getattr(args, "from_scratch", False)),
            synthetic_timing=getattr(args, "synthetic_timing", None),
        )
        if len(seed_list) > 1:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return 0


def _workflow_eval(args) -> int:
    from braindecoding.config import (
        load_yaml_with_extends,
        project_path,
        resolve_config_path,
    )
    from braindecoding.training.workflow_runner import run_evaluation_workflow

    dataset = args.dataset
    control_cfg = getattr(args, "control_config", None)
    if dataset is None and args.config is None:
        if control_cfg is not None:
            resolved_ctrl = resolve_config_path(project_path(control_cfg))
            if resolved_ctrl.is_file():
                raw_ctrl = load_yaml_with_extends(resolved_ctrl)
                if isinstance(raw_ctrl, dict):
                    dataset = (raw_ctrl.get("workflow") or {}).get("dataset")
        if dataset is None:
            dataset = DEFAULT_DATASET
    seed_list = _resolve_seed_list(args)
    run_evaluation_workflow(
        dataset,
        stage=args.stage,
        seed=seed_list if len(seed_list) > 1 else seed_list[0],
        split=args.split,
        subject=args.subject,
        num_subjects=args.num_subjects,
        subjects=args.subjects,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        precision=args.precision,
        window_seconds=getattr(args, "window_seconds", None),
        window_start_offset_seconds=getattr(
            args, "window_start_offset_seconds", None
        ),
        require_cache=args.require_cache,
        checkpoint_path=args.checkpoint if len(seed_list) == 1 else None,
        output_dir=args.output_dir,
        eval_subdir=getattr(args, "eval_subdir", None),
        exp_tag=getattr(args, "exp_tag", None),
        word_exp_tag=getattr(args, "word_exp_tag", None),
        config_path=args.config,
        control_config_path=control_cfg,
        shift_seconds=getattr(args, "shift_seconds", None),
        shift_mode=getattr(args, "shift_mode", None),
        preroll_seconds=getattr(args, "preroll_seconds", None),
        zero_signal_control=bool(getattr(args, "zero_signal_control", False)),
        subtraction_etas=getattr(args, "subtraction_etas", None),
        cms_mode=getattr(args, "cms_mode", None),
        cms_ema_decay=getattr(args, "cms_ema_decay", None),
        all_stages=args.all_stages,
        plot=not bool(getattr(args, "no_plot", False)),
        show_progress=not bool(getattr(args, "no_progress", False)),
        max_eval_rows=args.max_eval_rows,
        verbose=bool(getattr(args, "verbose", False)),
        control_method=getattr(args, "control_method", None),
        control_metric=getattr(args, "control_metric", None),
        common_horizon_delay=getattr(args, "common_horizon_delay", None),
        synthetic_timing=getattr(args, "synthetic_timing", None),
    )
    return 0


def _workflow_decode_sentences(args) -> int:
    from braindecoding.decoding.sentence_decoding_pipeline import (
        print_pipeline_summary,
        run_sequence_decoding_pipeline,
    )

    summary = run_sequence_decoding_pipeline(args)
    print_pipeline_summary(
        summary,
        json_output=bool(getattr(args, "json_output", False)),
        verbose=bool(getattr(args, "verbose", False)),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="brain-decoding")
    parser._negative_number_matcher = re.compile(
        r"^-\d+(?:\.\d+)?(?:,\s*[+-]?\d+(?:\.\d+)?)*$"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="列出主协议与补充实验")
    listing.add_argument("--legacy", action="store_true", help="只读列出历史词级配置")

    data = commands.add_parser("data", help="构建或检查 canonical derived 数据")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    data_check = data_commands.add_parser("check", help="只读验证 derived 数据")
    data_check.add_argument("dataset")
    data_build = data_commands.add_parser("build", help="构建 derived 数据")
    data_build.add_argument("dataset")
    data_build.add_argument("--events", action="store_true")
    data_build.add_argument("--signals", action="store_true")
    data_build.add_argument("--text", action="store_true")
    data_build.add_argument("--all", action="store_true")
    data_build.add_argument("--force", action="store_true")

    cache_cmd = commands.add_parser(
        "cache", help="预热并校验指定数据集与受试者子集的预处理特征缓存"
    )
    cache_cmd.add_argument(
        "--config",
        "-c",
        dest="config",
        default=None,
        help="可选传入 YAML 配置文件（如 configs/training/pallier2025_word_encoder.yaml）",
    )
    cache_cmd.add_argument(
        "--dataset",
        choices=(*MEG_DATASET_CHOICES, "all"),
        default=None,
        help="要预热缓存的数据集（未传 --config 时默认 pallier2025，支持 all）",
    )
    _add_subject_subset_args(cache_cmd)
    cache_cmd.add_argument(
        "--include-test",
        action="store_true",
        help="同时预热留出测试集信号缓存",
    )
    cache_cmd.add_argument(
        "--force",
        action="store_true",
        help="强制重新计算并覆盖已有缓存",
    )
    cache_cmd.add_argument(
        "--pnpl-root",
        default=None,
        help="PNPL / OpenNeuro 原始数据/H5 根目录（适用于 libribrain100 / pallier2025_full / pallier2025_read / armeni2022）",
    )
    cache_cmd.add_argument(
        "--split-policy",
        default=None,
        help="PNPL 数据划分策略（默认 simpleb2t；可选 pnpl_official / manifest）",
    )
    cache_cmd.add_argument(
        "--corpus",
        default=None,
        help="可选 LibriBrain100 语料筛选（如 sherlock / all；默认 all）",
    )
    cache_cmd.add_argument(
        "--sessions",
        default=None,
        help="可选 PNPL 会话白名单（逗号分隔，如 1,11,0）",
    )
    cache_cmd.add_argument(
        "--runs",
        default=None,
        help="可选 PNPL 运行编号白名单（逗号分隔，如 01,02,07,08）",
    )
    cache_cmd.add_argument(
        "--tasks",
        default=None,
        help="可选 PNPL 任务白名单（逗号分隔，如 Sherlock1,Sherlock2）",
    )
    cache_cmd.add_argument(
        "--include-run-key",
        action="append",
        default=None,
        help="可选精确指定 PNPL run_key（可重复传入，格式 sub,ses,task,run，如 0,1,Sherlock1,1）",
    )
    cache_cmd.add_argument(
        "--exclude-run-key",
        action="append",
        default=None,
        help="可选排除指定 PNPL run_key（可重复传入，格式 sub,ses,task,run，如 21,01,listen,08）",
    )
    cache_cmd.add_argument(
        "--no-download",
        action="store_true",
        help="禁用 PNPL 自动下载（仅使用本地已有原始/H5 文件）",
    )
    cache_cmd.add_argument(
        "--cleanup-raw",
        action="store_true",
        help="Colab 防爆盘模式：每物化并校验完一条记录（或被试）的 50 Hz 缓存后立即删除对应临时原始 H5/FIF",
    )
    cache_cmd.add_argument(
        "--mne-n-jobs",
        type=int,
        default=1,
        help="MNE 带通滤波与重采样线程并行数（默认 1；设 0 自动取 min(4, CPU核数)，使用共享内存 threading 后端）",
    )
    cache_cmd.add_argument(
        "--no-progress",
        action="store_true",
        help="禁用 tqdm 实时进度条（改用稀疏里程碑输出，避免网页端刷屏）",
    )

    smoke_cmd = commands.add_parser(
        "smoke", help="本地小样本极速冒烟测试（默认 2 Epoch + bf16-mixed）"
    )
    _add_training_workflow_args(smoke_cmd, default_epochs=2)

    train_cmd = commands.add_parser(
        "train", help="支持灵活受试者子集、YAML 配置文件、缓存校验与断点续训的正式训练入口"
    )
    _add_training_workflow_args(train_cmd, default_epochs=None)

    eval_run_cmd = commands.add_parser(
        "eval-run", help="评估已训练检查点（支持 val 验证集与 test 测试集、单阶段或全阶段对比及可视化绘图）"
    )
    _add_evaluation_workflow_args(eval_run_cmd)

    decode_cmd = commands.add_parser(
        "decode-sentences",
        help="执行序列解码协议（S3：神经词表得分导出、状态自适应校准、KV-Cache 单遍静态束搜索与 6 维语义评估）",
    )
    decode_cmd._negative_number_matcher = re.compile(
        r"^-\d+(?:\.\d+)?(?:,\s*[+-]?\d+(?:\.\d+)?)*$"
    )
    decode_cmd.add_argument(
        "--step",
        choices=("export", "calibrate", "decode", "evaluate", "all"),
        default="all",
        help="要执行的流水线步骤（默认：all）",
    )
    decode_cmd.add_argument(
        "--config",
        "-c",
        default="configs/decoding/sequence_decoding_protocol.yaml",
        help=(
            "S3 序列解码协议 YAML（支持逗号分隔批量传入多份协议配置并共享单次加载的 LLM）或神经训练阶段 YAML 配置文件路径"
            "（若传入如 configs/training/siamese_debiased/pallier2025_siamese_debiased_prefix_revision.yaml 的训练配置，"
            "将自动加载默认 S3 协议并提取 dataset、revision_stage 与 window_seconds）"
        ),
    )
    decode_cmd.add_argument(
        "--training-config",
        default=None,
        help="可选显式指定神经编码器训练阶段 YAML 配置文件路径（如 configs/training/siamese_debiased/pallier2025_siamese_debiased_prefix_revision.yaml）",
    )
    decode_cmd.add_argument(
        "--dataset",
        choices=MEG_DATASET_CHOICES,
        default=DEFAULT_DATASET,
        help="目标数据集（默认：pallier2025）",
    )
    decode_cmd.add_argument(
        "--split",
        choices=("val", "test"),
        default="test",
        help="解码与评估目标划分（默认：test）",
    )
    decode_cmd.add_argument(
        "--seed",
        "--seeds",
        dest="seed",
        type=_parse_seed_argument,
        default=0,
        help="随机种子：支持单种子（如 0）或逗号分隔的多种子列表（如 0,1,2；默认：0）",
    )
    _add_subject_subset_args(decode_cmd)
    decode_cmd.add_argument("--exp-tag", default=None, help="可选神经训练实验标签")
    decode_cmd.add_argument("--word-exp-tag", default=None, help="可选阶段 1 (Word-Only) 实验标签")
    decode_cmd.add_argument("--context-exp-tag", default=None, help="可选阶段 2.1 (Full-Context) 实验标签")
    decode_cmd.add_argument("--revision-exp-tag", default=None, help="可选阶段 2.2/2.3 (Rolling-K0/K1/K2) 实验标签")
    decode_cmd.add_argument("--word-config", default=None, help="可选阶段 1 (Word-Only) 训练 YAML 配置文件")
    decode_cmd.add_argument("--context-config", default=None, help="可选阶段 2.1 (Full-Context) 训练 YAML 配置文件")
    decode_cmd.add_argument("--revision-config", default=None, help="可选阶段 2.2/2.3 (Rolling-K0/K1/K2) 训练 YAML 配置文件")
    decode_cmd.add_argument("--word-checkpoint", default=None, help="可选显式指定阶段 1 (Word-Only) 检查点路径")
    decode_cmd.add_argument("--context-checkpoint", default=None, help="可选显式指定阶段 2.1 (Full-Context) 检查点路径")
    decode_cmd.add_argument("--revision-checkpoint", default=None, help="可选显式指定阶段 2.2/2.3 (Rolling-K0/K1/K2) 检查点路径")
    decode_cmd.add_argument(
        "--revision-stage",
        choices=("auto", "revision", "prefix_revision"),
        default="auto",
        help="可选指定 K0/K1/K2 神经表征来源阶段：auto（默认自动检测或优先 revision 回退 prefix_revision）、revision (Stage 2.2) 或 prefix_revision (Stage 2.3)",
    )
    decode_cmd.add_argument("--window-seconds", type=float, default=None, help="可选覆写单字脑信号时间窗长度（秒）")
    decode_cmd.add_argument("--window-start-offset-seconds", type=float, default=None, help="可选覆写相对词起始时刻的窗口起点偏移（秒）")
    decode_cmd.add_argument("--language-model", default=None, help="可选覆写因果语言模型名称或路径")
    decode_cmd.add_argument("--top-k", type=int, default=None, help="可选覆写神经候选词截断数量 K")
    decode_cmd.add_argument("--beam-width", type=int, default=None, help="可选覆写定稿主干束宽 B")
    decode_cmd.add_argument("--temperature", default=None, help="可选覆写校准温度网格（如 0.05,0.07 或 0.05）")
    decode_cmd.add_argument("--cms-eta", type=float, default=None, help="可选覆写共模扣除系数 eta（默认：从协议 YAML 读取 0.5；amortized_timing 默认 0.0）")
    decode_cmd.add_argument(
        "--cms-mode",
        choices=(
            "historical_shifts",
            "leave_one_out",
            "causal_ema",
            "pos_causal_ema",
            "pos_causal_cms",
        ),
        default=None,
        help="可选覆写 S3 共模扣除模式：historical_shifts、causal_ema 或 pos_causal_ema（句内位置分桶在线因果 EMA，0 次额外错位前向）",
    )
    decode_cmd.add_argument("--cms-ema-decay", type=float, default=None, help="因果 EMA 共模扣除指数衰减率 alpha（默认：0.99）")
    decode_cmd.add_argument(
        "--shift-mode",
        choices=("deterministic_circular", "preroll"),
        default=None,
        help="可选覆写负对照错位采样模式：deterministic_circular 或 preroll",
    )
    decode_cmd.add_argument("--preroll-seconds", type=float, default=None, help="Pre-Roll 因果校准缓冲区秒数（默认：45.0）")
    decode_cmd.add_argument("--control-shift-seconds", type=float, default=None, help="可选覆写负对照错位秒数")
    decode_cmd.add_argument("--k-observations", default=None, help="可选覆写跨被试聚合观测数列表（默认：1,2,5,10）")
    decode_cmd.add_argument("--vocab-sizes", default=None, help="可选覆写多尺度候选词表规模列表（默认：50,100,full；支持 50,100,full,250）")
    decode_cmd.add_argument("--core-vocab-size", default=None, help="可选覆写高覆盖核心基准词表规模（默认：full）")
    decode_cmd.add_argument(
        "--protocol-mode",
        choices=(
            "auto",
            "simple",
            "full",
            "l5_sentence_matched_closed_set",
            "open_segment_full_vocabulary",
        ),
        default="auto",
        help=(
            "可选显式指定 S3 序列解码协议模式：auto（默认按 YAML / 子目录名 / min_sentence_length 自动识别）、"
            "simple（简化句子解码协议：L >= 5 句表同源闭集）或 full（完整句子解码协议：n=1,940 全词表开放句段）"
        ),
    )
    decode_cmd.add_argument("--min-sentence-length", type=int, default=None, help="流式滚动物理最小句长准入（R=2 时默认 L >= 2R + 1 = 5；设为 0 启用完整开放句段协议）")
    decode_cmd.add_argument("--max-segments", type=int, default=None, help="可选限制最大解码段落数")
    decode_cmd.add_argument("--output-dir", default=None, help="可选显式指定输出根目录")
    decode_cmd.add_argument(
        "--sequence-subdir",
        default=None,
        help="序列解码结果保存子目录名（默认：simple_sequence_decoding；支持 causal_simple_sequence_decoding / causal_sequence_decoding / raw_simple_sequence_decoding / raw_sequence_decoding 等成对隔离子目录并自动跨目录复用匹配 .pt 与校准超参）",
    )
    decode_cmd.add_argument("--export-path", default=None, help="可选显式指定神经词表得分 .pt 路径")
    decode_cmd.add_argument("--calibration-path", default=None, help="可选显式指定状态校准 JSON 路径")
    decode_cmd.add_argument("--decoding-path", default=None, help="可选显式指定解码输出 JSON 路径")
    decode_cmd.add_argument("--no-bertscore", action="store_true", help="禁用预计算词向量计算 BERTScore")
    decode_cmd.add_argument("--no-plot", action="store_true", help="禁用可视化图表生成")
    decode_cmd.add_argument("--no-progress", action="store_true", help="禁用 tqdm 实时进度条")
    decode_cmd.add_argument("--json", dest="json_output", action="store_true", help="输出原始 JSON 而非格式化对比表格")
    decode_cmd.add_argument(
        "--shared-language-weight",
        action="store_true",
        default=None,
        help="校准时令 K0/K1/K2 共享同一语言模型权重 λ_r >= 0.05（默认按状态自适应正下界单调递减 λ_K0 >= λ_K1 >= λ_K2 >= 0.05）",
    )
    decode_cmd.add_argument("--force", action="store_true", help="强制重跑全部步骤，忽略已保存的匹配缓存与中间解码产物")
    decode_cmd.add_argument("--device", default=None, help="计算设备（cuda / cpu）")
    decode_cmd.add_argument("--verbose", "-v", action="store_true", help="打印完整宽表拆解报告（默认输出单屏 <= 86 列核心执行摘要）")

    show = commands.add_parser("show", help="显示当前协议或显式指定的历史配置")
    show.add_argument("experiment")
    show.add_argument("--resolved", action="store_true", help="显示协议索引元数据或历史完整配置")
    preflight = commands.add_parser("preflight", help="只读检查显式指定的历史词级配置")
    preflight.add_argument("experiment")
    run = commands.add_parser("run", help="已停用；显示当前专用入口")
    run.add_argument("experiment")
    evaluate = commands.add_parser("evaluate", help="已停用；显示当前专用入口")
    evaluate.add_argument("experiment")
    status = commands.add_parser("status", help="查看当前协议保存的状态")
    status.add_argument("experiment", nargs="?")
    status.add_argument("--legacy", action="store_true", help="只读查看历史词级运行状态")
    audit = commands.add_parser("audit", help="已停用；显示当前专用入口")
    audit.add_argument("experiment")
    audit.add_argument("--mapping-only", action="store_true")
    audit.add_argument("--device", default="auto")
    report = commands.add_parser(
        "report",
        help="0秒读取已保存评估 JSON/目录打印精简报表或独立重绘图表（亦支持查看协议报告）",
    )
    report.add_argument(
        "experiment",
        nargs="?",
        default=None,
        help="可选：评估 JSON 文件路径、运行目录或协议标识符",
    )
    report.add_argument(
        "--input",
        "-i",
        dest="input_path",
        default=None,
        help="已保存评估 JSON 文件或运行目录路径（自动识别 5 种评估协议）",
    )
    report.add_argument(
        "--config",
        "-c",
        dest="config",
        default=None,
        help="可选：通过 YAML 配置文件定位运行目录与已保存评估报告",
    )
    report.add_argument(
        "--dataset",
        choices=MEG_DATASET_CHOICES,
        default=None,
        help="可选：通过数据集名称定位已保存评估报告",
    )
    report.add_argument(
        "--stage",
        choices=(
            "word",
            "context",
            "revision",
            "prefix_revision",
            "1",
            "2.1",
            "2.2",
            "2.3",
            "stage1",
            "stage2.1",
            "stage2.2",
            "stage2.3",
        ),
        default=None,
        help="可选：通过阶段名称定位已保存评估报告",
    )
    report.add_argument(
        "--seed",
        "--seeds",
        dest="seed",
        type=_parse_seed_argument,
        default=0,
        help="可选：随机种子（支持 0 或 0,1,2）",
    )
    report.add_argument(
        "--split",
        choices=("val", "test"),
        default=None,
        help="可选：数据集划分（val 或 test，默认 test）",
    )
    report.add_argument(
        "--exp-tag",
        default=None,
        help="可选：超参数实验标签（定位 <results_dir>/<dataset>/<exp_tag>/<stage>/...）",
    )
    report.add_argument(
        "--word-exp-tag",
        default=None,
        help="可选：阶段 1 (word) 实验标签",
    )
    _add_subject_subset_args(report)
    report.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="输出完整宽表诊断拆解（默认输出紧凑单屏 <= 86 列 Executive Summary）",
    )
    report.add_argument(
        "--replot",
        action="store_true",
        help="从已保存 JSON 零开销重新绘制对应 PNG + PDF 可视化图表",
    )
    report.add_argument(
        "--output-dir",
        default=None,
        help="配合 --replot 时指定图表输出目录（默认输出至原 figures/ 目录）",
    )
    report.add_argument(
        "--control-method",
        default=None,
        help="显式指定多种子负对照报表使用的一个或多个控制/去偏方法（支持逗号或分号分隔多方法及 all，如 raw,cms:eta=0.8,subspace:K=8,eta=0.8,gate=off,subspace:best_gap）",
    )
    report.add_argument(
        "--control-metric",
        default=None,
        help="显式指定多种子负对照报表同时输出与选优的一个或多个主评估指标（支持逗号分隔多指标及 all，如 vocab50_macro_top10,vocab50_macro_top1,full_vocab_macro_top10,k2_vocab50_macro_top10）",
    )
    report.add_argument("--write", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "list":
            return _print_list(args.legacy)
        if args.command == "data":
            return _data_check(args.dataset) if args.data_command == "check" else _data_build(args)
        if args.command == "cache":
            return _workflow_cache(args)
        if args.command == "smoke":
            return _workflow_train(args, mode="smoke")
        if args.command == "train":
            return _workflow_train(args, mode="train")
        if args.command == "eval-run":
            return _workflow_eval(args)
        if args.command == "decode-sentences":
            return _workflow_decode_sentences(args)
        if args.command == "show":
            return _show(args.experiment, args.resolved)
        if args.command == "preflight":
            return _preflight(args.experiment)
        if args.command == "run":
            return _retired_execution("run", args.experiment)
        if args.command == "evaluate":
            return _retired_execution("evaluate", args.experiment)
        if args.command == "status":
            return _print_status(args.experiment, args.legacy)
        if args.command == "audit":
            return _retired_execution("audit", args.experiment)
        if args.command == "report":
            return _report(args)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    raise AssertionError(f"未处理的命令：{args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
