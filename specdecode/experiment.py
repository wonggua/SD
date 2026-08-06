from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from .core import GenerationResult, SpeculativeDecoder


DEFAULT_DRAFT_MODEL = (
    "/root/autodl-tmp/huggingface_cache/hub/"
    "models--Qwen--Qwen2.5-0.5B-Instruct"
)
DEFAULT_TARGET_MODEL = (
    "/root/autodl-tmp/huggingface_cache/hub/"
    "models--Qwen--Qwen2.5-3B-Instruct"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "scenarios.jsonl"

CACHE_MODES = {
    "kv": True,
    "no_kv": False,
}

CSV_FIELDS = [
    "task_id",
    "scenario",
    "language",
    "source",
    "cache_mode",
    "speculative_mode",
    "parallel_lookahead_tokens",
    "draft_length",
    "prompt_tokens",
    "baseline_generated_tokens",
    "generated_tokens",
    "baseline_stop_reason",
    "stop_reason",
    "accepted_draft_tokens",
    "proposed_draft_tokens",
    "acceptance_rate",
    "baseline_seconds",
    "baseline_seconds_std",
    "speculative_seconds",
    "speculative_seconds_std",
    "draft_to_target_communication_seconds",
    "draft_to_target_communication_seconds_std",
    "draft_to_target_communication_fraction",
    "draft_to_target_communication_calls",
    "draft_to_target_communicated_tokens",
    "draft_to_target_communicated_bytes",
    "draft_to_target_communication_ms_per_call",
    "draft_to_target_peer_access",
    "baseline_tokens_per_second",
    "speculative_tokens_per_second",
    "speedup",
    "output_match",
    "iterations",
    "overlap_iterations",
    "parallel_draft_tokens",
    "discarded_draft_tokens",
    "target_bonus_tokens",
    "draft_forward_calls",
    "target_forward_calls",
    "repeats",
    "max_new_tokens",
    "ignore_eos",
    "draft_device",
    "target_device",
    "draft_compiled",
    "draft_dtype",
    "target_dtype",
    "draft_model",
    "target_model",
    "completion_sha256",
]


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    scenario: str
    language: str
    source: str
    prompt: str
    prompt_token_ids: list[int]


@dataclass(frozen=True)
class RepeatedResult:
    representative: GenerationResult
    elapsed_mean: float
    elapsed_std: float
    communication_elapsed_mean: float
    communication_elapsed_std: float


def resolve_model_path(model_path: str) -> str:
    """Resolve either a model snapshot or a Hugging Face cache repository root."""

    path = Path(model_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Model path does not exist: {path}")
    path = path.resolve()

    if (path / "config.json").is_file():
        return str(path)

    ref_file = path / "refs" / "main"
    if ref_file.is_file():
        revision = ref_file.read_text(encoding="utf-8").strip()
        snapshot = path / "snapshots" / revision
        if (snapshot / "config.json").is_file():
            return str(snapshot.resolve())

    snapshots = [
        candidate
        for candidate in (path / "snapshots").glob("*")
        if (candidate / "config.json").is_file()
    ]
    if len(snapshots) == 1:
        return str(snapshots[0].resolve())

    raise FileNotFoundError(
        f"{path} is neither a model snapshot nor an unambiguous Hugging Face cache root."
    )


def _dtype_argument(name: str) -> str | torch.dtype:
    mapping: dict[str, str | torch.dtype] = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[name]


def _resolve_dtype_names(args: argparse.Namespace) -> tuple[str, str]:
    """Resolve independent model dtypes while preserving ``--dtype`` compatibility."""

    shared_dtype = getattr(args, "dtype", None)
    draft_dtype = getattr(args, "draft_dtype", None) or shared_dtype or "float32"
    target_dtype = getattr(args, "target_dtype", None) or shared_dtype or "float32"
    return draft_dtype, target_dtype


def load_decoder(
    args: argparse.Namespace,
) -> tuple[SpeculativeDecoder, Any, str, str, str, str]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this experiment requires two visible GPUs.")
    if torch.cuda.device_count() < 2:
        raise RuntimeError(
            f"Two visible GPUs are required, but found {torch.cuda.device_count()}."
        )
    draft_device = torch.device(args.draft_device)
    target_device = torch.device(args.target_device)
    if draft_device.type != "cuda" or target_device.type != "cuda":
        raise ValueError("draft-device and target-device must both be CUDA devices")
    if draft_device.index is None or target_device.index is None:
        raise ValueError("Use explicit CUDA indices, for example cuda:0 and cuda:1")
    if draft_device == target_device:
        raise ValueError("draft-device and target-device must be different GPUs")
    visible_gpu_count = torch.cuda.device_count()
    if draft_device.index >= visible_gpu_count or target_device.index >= visible_gpu_count:
        raise ValueError(
            f"Requested {draft_device} and {target_device}, but only "
            f"{visible_gpu_count} GPUs are visible"
        )

    draft_path = resolve_model_path(args.draft_model)
    target_path = resolve_model_path(args.target_model)
    draft_dtype_name, target_dtype_name = _resolve_dtype_names(args)
    draft_load_dtype = _dtype_argument(draft_dtype_name)
    target_load_dtype = _dtype_argument(target_dtype_name)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(
        f"Loading {draft_dtype_name} draft model on {draft_device}: {draft_path}",
        flush=True,
    )
    draft_model = AutoModelForCausalLM.from_pretrained(
        draft_path,
        local_files_only=True,
        dtype=draft_load_dtype,
        attn_implementation="sdpa",
    ).to(draft_device)

    print(
        f"Loading {target_dtype_name} target model on {target_device}: {target_path}",
        flush=True,
    )
    target_model = AutoModelForCausalLM.from_pretrained(
        target_path,
        local_files_only=True,
        dtype=target_load_dtype,
        attn_implementation="sdpa",
    ).to(target_device)

    draft_tokenizer = AutoTokenizer.from_pretrained(
        draft_path, local_files_only=True, use_fast=True
    )
    tokenizer = AutoTokenizer.from_pretrained(
        target_path, local_files_only=True, use_fast=True
    )

    draft_eos = draft_model.generation_config.eos_token_id
    if draft_eos is None:
        draft_eos = draft_model.config.eos_token_id
    target_eos = target_model.generation_config.eos_token_id
    if target_eos is None:
        target_eos = target_model.config.eos_token_id
    draft_eos_ids = (
        set()
        if draft_eos is None
        else ({draft_eos} if isinstance(draft_eos, int) else set(draft_eos))
    )
    target_eos_ids = (
        set()
        if target_eos is None
        else ({target_eos} if isinstance(target_eos, int) else set(target_eos))
    )
    if draft_eos_ids != target_eos_ids:
        raise ValueError("Draft and target EOS token IDs differ.")
    if draft_tokenizer.get_vocab() != tokenizer.get_vocab():
        raise ValueError("Draft and target token-to-ID vocabularies differ.")
    if draft_tokenizer.chat_template != tokenizer.chat_template:
        raise ValueError("Draft and target chat templates differ.")
    tokenizer_vocab_size = len(tokenizer)
    for role, model in (("Draft", draft_model), ("Target", target_model)):
        if model.config.vocab_size < tokenizer_vocab_size:
            raise ValueError(
                f"{role} model output vocabulary ({model.config.vocab_size}) is "
                f"smaller than the tokenizer vocabulary ({tokenizer_vocab_size})."
            )

    draft_dtype = str(next(draft_model.parameters()).dtype).removeprefix("torch.")
    target_dtype = str(next(target_model.parameters()).dtype).removeprefix("torch.")

    decoder = SpeculativeDecoder(
        draft_model=draft_model,
        target_model=target_model,
        draft_device=draft_device,
        target_device=target_device,
        eos_token_ids=target_eos_ids,
        tokenizer_vocab_size=tokenizer_vocab_size,
    )
    compile_draft = (
        getattr(args, "compile_draft", False)
        and getattr(args, "speculative_mode", "parallel") == "parallel"
        and "kv" in getattr(args, "cache_modes", ["kv"])
    )
    if compile_draft:
        print(
            "Enabling lazy torch.compile for the cached parallel draft path; "
            "the first warmup can take several minutes.",
            flush=True,
        )
        decoder.enable_parallel_draft_compile()
    return (
        decoder,
        tokenizer,
        draft_path,
        target_path,
        draft_dtype,
        target_dtype,
    )


def _extract_task(
    record: dict[str, Any], line_number: int, default_source: str
) -> tuple[str, str, str, str, str]:
    task_id = record.get("task_id", record.get("question_id", line_number))
    prompt = record.get("prompt")
    if prompt is None:
        turns = record.get("turns")
        if isinstance(turns, list) and turns:
            prompt = turns[0]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Dataset line {line_number} has no non-empty prompt")

    scenario = record.get("scenario")
    if scenario is None:
        category = record.get("category")
        scenario = (
            "code_completion"
            if category == "code" or "question_id" in record
            else category or "unspecified"
        )
    language = record.get("language")
    if language is None:
        language = (
            "python"
            if scenario in {"code_generation", "code_completion"}
            else "unspecified"
        )
    source = record.get("source", default_source)
    if not isinstance(scenario, str) or not scenario.strip():
        raise ValueError(f"Dataset line {line_number} has an invalid scenario")
    if not isinstance(language, str) or not language.strip():
        raise ValueError(f"Dataset line {line_number} has an invalid language")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"Dataset line {line_number} has an invalid source")

    return (
        str(task_id),
        scenario.strip(),
        language.strip(),
        source.strip(),
        prompt.strip(),
    )


def load_tasks(
    dataset_path: Path,
    tokenizer: Any,
    *,
    use_chat_template: bool,
    max_tasks: int | None,
    task_ids: set[str] | None,
) -> list[BenchmarkTask]:
    tasks: list[BenchmarkTask] = []
    with dataset_path.open("r", encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            if not line.strip():
                continue
            task_id, scenario, language, source, prompt = _extract_task(
                json.loads(line), line_number, dataset_path.stem
            )
            if task_ids is not None and task_id not in task_ids:
                continue

            if use_chat_template:
                token_ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            else:
                token_ids = tokenizer.encode(prompt, add_special_tokens=True)

            tasks.append(
                BenchmarkTask(
                    task_id=task_id,
                    scenario=scenario,
                    language=language,
                    source=source,
                    prompt=prompt,
                    prompt_token_ids=token_ids,
                )
            )
            if max_tasks is not None and len(tasks) >= max_tasks:
                break

    if not tasks:
        raise ValueError("No tasks matched the dataset filters")
    return tasks


def repeat_generation(
    generation: Callable[[], GenerationResult], repeats: int
) -> RepeatedResult:
    results = [generation() for _ in range(repeats)]
    expected_tokens = results[0].token_ids
    expected_counts = (
        results[0].accepted_draft_tokens,
        results[0].proposed_draft_tokens,
    )
    expected_communication_counts = (
        results[0].draft_to_target_communication_calls,
        results[0].draft_to_target_communicated_tokens,
        results[0].draft_to_target_communicated_bytes,
    )
    expected_parallel_counts = (
        results[0].overlap_iterations,
        results[0].parallel_draft_tokens,
        results[0].discarded_draft_tokens,
        results[0].target_bonus_tokens,
    )

    for result in results[1:]:
        if result.token_ids != expected_tokens:
            raise RuntimeError("Greedy generation changed across repeats")
        if result.stop_reason != results[0].stop_reason:
            raise RuntimeError("Generation stop reason changed across repeats")
        if (
            result.accepted_draft_tokens,
            result.proposed_draft_tokens,
        ) != expected_counts:
            raise RuntimeError("Acceptance counts changed across repeats")
        if (
            result.draft_to_target_communication_calls,
            result.draft_to_target_communicated_tokens,
            result.draft_to_target_communicated_bytes,
        ) != expected_communication_counts:
            raise RuntimeError("Communication counts changed across repeats")
        if (
            result.overlap_iterations,
            result.parallel_draft_tokens,
            result.discarded_draft_tokens,
            result.target_bonus_tokens,
        ) != expected_parallel_counts:
            raise RuntimeError("Parallel-work counts changed across repeats")

    timings = [result.elapsed_seconds for result in results]
    communication_timings = [
        result.draft_to_target_communication_seconds for result in results
    ]
    elapsed_std = statistics.stdev(timings) if len(timings) > 1 else 0.0
    communication_elapsed_std = (
        statistics.stdev(communication_timings)
        if len(communication_timings) > 1
        else 0.0
    )
    return RepeatedResult(
        representative=results[0],
        elapsed_mean=statistics.mean(timings),
        elapsed_std=elapsed_std,
        communication_elapsed_mean=statistics.mean(communication_timings),
        communication_elapsed_std=communication_elapsed_std,
    )


def _sha256_token_ids(token_ids: list[int]) -> str:
    serialized = ",".join(str(token_id) for token_id in token_ids).encode("ascii")
    return hashlib.sha256(serialized).hexdigest()


def _warm_up(
    decoder: SpeculativeDecoder,
    prompt_token_ids: list[int],
    cache_modes: list[str],
    draft_lengths: list[int],
    warmup_tokens: int,
    ignore_eos: bool,
    speculative_mode: str,
    max_new_tokens: int,
    parallel_lookahead_tokens: int,
) -> None:
    if warmup_tokens <= 0:
        return
    print("Warming up unmeasured model paths...", flush=True)
    if (
        decoder.draft_compiled
        and speculative_mode == "parallel"
        and "kv" in cache_modes
    ):
        print(
            "Compiling and generalizing the cached draft graph to the measured "
            "generation length...",
            flush=True,
        )
        decoder.generate_speculative(
            prompt_token_ids,
            max(max_new_tokens, warmup_tokens),
            max(draft_lengths),
            use_kv_cache=True,
            ignore_eos=True,
            execution_mode="parallel",
            parallel_lookahead_tokens=parallel_lookahead_tokens,
        )
    for cache_mode in cache_modes:
        use_kv_cache = CACHE_MODES[cache_mode]
        decoder.generate_target(
            prompt_token_ids,
            warmup_tokens,
            use_kv_cache=use_kv_cache,
            ignore_eos=ignore_eos,
        )
        for draft_length in draft_lengths:
            decoder.generate_speculative(
                prompt_token_ids,
                warmup_tokens,
                draft_length,
                use_kv_cache=use_kv_cache,
                ignore_eos=ignore_eos,
                execution_mode=speculative_mode,
                parallel_lookahead_tokens=parallel_lookahead_tokens,
            )


def run_experiment(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    (
        decoder,
        tokenizer,
        draft_path,
        target_path,
        draft_dtype,
        target_dtype,
    ) = load_decoder(args)
    tasks = load_tasks(
        args.dataset,
        tokenizer,
        use_chat_template=not args.no_chat_template,
        max_tasks=args.max_tasks,
        task_ids=set(args.task_ids) if args.task_ids else None,
    )
    print(f"Loaded {len(tasks)} benchmark tasks from {args.dataset}", flush=True)

    context_window = min(
        int(decoder.draft_model.config.max_position_embeddings),
        int(decoder.target_model.config.max_position_embeddings),
    )
    oversized_tasks = [
        task.task_id
        for task in tasks
        if len(task.prompt_token_ids) + args.max_new_tokens > context_window
    ]
    if oversized_tasks:
        raise ValueError(
            f"Tasks exceed the {context_window}-token model context window: "
            f"{', '.join(oversized_tasks[:10])}"
        )

    _warm_up(
        decoder,
        tasks[0].prompt_token_ids,
        args.cache_modes,
        args.draft_lengths,
        args.warmup_tokens,
        args.ignore_eos,
        args.speculative_mode,
        args.max_new_tokens,
        args.parallel_lookahead_tokens,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    total_rows = len(tasks) * len(args.cache_modes) * len(args.draft_lengths)
    completed_rows = 0

    with args.output.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for cache_mode in args.cache_modes:
            use_kv_cache = CACHE_MODES[cache_mode]
            for task in tasks:
                baseline = repeat_generation(
                    lambda: decoder.generate_target(
                        task.prompt_token_ids,
                        args.max_new_tokens,
                        use_kv_cache=use_kv_cache,
                        ignore_eos=args.ignore_eos,
                    ),
                    args.repeats,
                )

                for draft_length in args.draft_lengths:
                    speculative = repeat_generation(
                        lambda: decoder.generate_speculative(
                            task.prompt_token_ids,
                            args.max_new_tokens,
                            draft_length,
                            use_kv_cache=use_kv_cache,
                            ignore_eos=args.ignore_eos,
                            execution_mode=args.speculative_mode,
                            parallel_lookahead_tokens=(
                                args.parallel_lookahead_tokens
                            ),
                        ),
                        args.repeats,
                    )

                    baseline_result = baseline.representative
                    speculative_result = speculative.representative
                    output_match = (
                        speculative_result.token_ids == baseline_result.token_ids
                    )
                    if not output_match:
                        speedup = math.nan
                    else:
                        speedup = baseline.elapsed_mean / speculative.elapsed_mean

                    generated_tokens = len(speculative_result.token_ids)
                    baseline_generated_tokens = len(baseline_result.token_ids)
                    communication_fraction = (
                        speculative.communication_elapsed_mean
                        / speculative.elapsed_mean
                        if speculative.elapsed_mean > 0
                        else math.nan
                    )
                    communication_ms_per_call = (
                        1000.0
                        * speculative.communication_elapsed_mean
                        / speculative_result.draft_to_target_communication_calls
                        if speculative_result.draft_to_target_communication_calls > 0
                        else 0.0
                    )
                    writer.writerow(
                        {
                            "task_id": task.task_id,
                            "scenario": task.scenario,
                            "language": task.language,
                            "source": task.source,
                            "cache_mode": cache_mode,
                            "speculative_mode": args.speculative_mode,
                            "parallel_lookahead_tokens": (
                                args.parallel_lookahead_tokens
                            ),
                            "draft_length": draft_length,
                            "prompt_tokens": len(task.prompt_token_ids),
                            "baseline_generated_tokens": baseline_generated_tokens,
                            "generated_tokens": generated_tokens,
                            "baseline_stop_reason": baseline_result.stop_reason,
                            "stop_reason": speculative_result.stop_reason,
                            "accepted_draft_tokens": speculative_result.accepted_draft_tokens,
                            "proposed_draft_tokens": speculative_result.proposed_draft_tokens,
                            "acceptance_rate": f"{speculative_result.acceptance_rate:.8f}",
                            "baseline_seconds": f"{baseline.elapsed_mean:.8f}",
                            "baseline_seconds_std": f"{baseline.elapsed_std:.8f}",
                            "speculative_seconds": f"{speculative.elapsed_mean:.8f}",
                            "speculative_seconds_std": f"{speculative.elapsed_std:.8f}",
                            "draft_to_target_communication_seconds": (
                                f"{speculative.communication_elapsed_mean:.8f}"
                            ),
                            "draft_to_target_communication_seconds_std": (
                                f"{speculative.communication_elapsed_std:.8f}"
                            ),
                            "draft_to_target_communication_fraction": (
                                f"{communication_fraction:.8f}"
                            ),
                            "draft_to_target_communication_calls": (
                                speculative_result.draft_to_target_communication_calls
                            ),
                            "draft_to_target_communicated_tokens": (
                                speculative_result.draft_to_target_communicated_tokens
                            ),
                            "draft_to_target_communicated_bytes": (
                                speculative_result.draft_to_target_communicated_bytes
                            ),
                            "draft_to_target_communication_ms_per_call": (
                                f"{communication_ms_per_call:.8f}"
                            ),
                            "draft_to_target_peer_access": (
                                decoder.draft_to_target_peer_access
                            ),
                            "baseline_tokens_per_second": (
                                f"{baseline_generated_tokens / baseline.elapsed_mean:.8f}"
                            ),
                            "speculative_tokens_per_second": (
                                f"{generated_tokens / speculative.elapsed_mean:.8f}"
                            ),
                            "speedup": f"{speedup:.8f}",
                            "output_match": output_match,
                            "iterations": speculative_result.iterations,
                            "overlap_iterations": (
                                speculative_result.overlap_iterations
                            ),
                            "parallel_draft_tokens": (
                                speculative_result.parallel_draft_tokens
                            ),
                            "discarded_draft_tokens": (
                                speculative_result.discarded_draft_tokens
                            ),
                            "target_bonus_tokens": (
                                speculative_result.target_bonus_tokens
                            ),
                            "draft_forward_calls": speculative_result.draft_forward_calls,
                            "target_forward_calls": speculative_result.target_forward_calls,
                            "repeats": args.repeats,
                            "max_new_tokens": args.max_new_tokens,
                            "ignore_eos": args.ignore_eos,
                            "draft_device": str(decoder.draft_device),
                            "target_device": str(decoder.target_device),
                            "draft_compiled": decoder.draft_compiled,
                            "draft_dtype": draft_dtype,
                            "target_dtype": target_dtype,
                            "draft_model": draft_path,
                            "target_model": target_path,
                            "completion_sha256": _sha256_token_ids(
                                speculative_result.token_ids
                            ),
                        }
                    )
                    output_file.flush()
                    completed_rows += 1
                    print(
                        f"[{completed_rows}/{total_rows}] task={task.task_id} "
                        f"scenario={task.scenario} cache={cache_mode} "
                        f"mode={args.speculative_mode} "
                        f"gamma={draft_length} "
                        f"lookahead={args.parallel_lookahead_tokens} "
                        f"accept={speculative_result.acceptance_rate:.3f} "
                        f"comm={1000.0 * speculative.communication_elapsed_mean:.3f}ms "
                        f"speedup={speedup:.3f}x match={output_match}",
                        flush=True,
                    )

    print(f"CSV written to {args.output.resolve()}", flush=True)
    return args.output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure greedy speculative-decoding acceptance and speedup for "
            "fixed draft lengths, with and without KV cache."
        )
    )
    parser.add_argument("--draft-model", default=DEFAULT_DRAFT_MODEL)
    parser.add_argument("--target-model", default=DEFAULT_TARGET_MODEL)
    parser.add_argument("--draft-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="legacy shared dtype override for both models",
    )
    parser.add_argument(
        "--draft-dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="draft model dtype; default: float16",
    )
    parser.add_argument(
        "--target-dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="target model and autoregressive baseline dtype; default: float16",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="JSONL with {task_id,prompt} or {question_id,turns} records",
    )
    parser.add_argument(
        "--draft-lengths",
        type=int,
        nargs="+",
        default=list(range(1, 11)),
        metavar="N",
        help=(
            "fixed draft lengths to benchmark independently; "
            "default: every gamma from 1 through 10"
        ),
    )
    parser.add_argument(
        "--cache-modes",
        nargs="+",
        choices=list(CACHE_MODES),
        default=list(CACHE_MODES),
    )
    parser.add_argument(
        "--speculative-mode",
        choices=["parallel", "serial"],
        default="parallel",
        help=(
            "parallel overlaps target verification with next-block drafting; "
            "serial preserves the original implementation"
        ),
    )
    parser.add_argument(
        "--compile-draft",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "compile the hot cached draft decode path with TorchInductor; "
            "the first warmup can take several minutes"
        ),
    )
    parser.add_argument(
        "--parallel-lookahead-tokens",
        type=int,
        default=2,
        metavar="N",
        help=(
            "fixed number of next-block draft tokens generated during target "
            "verification; default: 2"
        ),
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--task-ids", nargs="+")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup-tokens", type=int, default=8)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if any(length <= 0 for length in args.draft_lengths):
        parser.error("--draft-lengths values must all be positive")
    if len(set(args.draft_lengths)) != len(args.draft_lengths):
        parser.error("--draft-lengths must not contain duplicates")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.max_tasks is not None and args.max_tasks <= 0:
        parser.error("--max-tasks must be positive")
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.warmup_tokens < 0:
        parser.error("--warmup-tokens must be non-negative")
    if args.parallel_lookahead_tokens <= 0:
        parser.error("--parallel-lookahead-tokens must be positive")
    if not args.dataset.is_file():
        parser.error(f"dataset does not exist: {args.dataset}")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    run_experiment(args)


if __name__ == "__main__":
    main()
