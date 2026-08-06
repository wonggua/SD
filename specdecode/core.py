from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Iterable, Literal

import torch


@dataclass(frozen=True)
class GenerationResult:
    """One measured generation."""

    token_ids: list[int]
    elapsed_seconds: float
    stop_reason: str = "max_new_tokens"
    accepted_draft_tokens: int = 0
    proposed_draft_tokens: int = 0
    iterations: int = 0
    draft_forward_calls: int = 0
    target_forward_calls: int = 0
    draft_to_target_communication_seconds: float = 0.0
    draft_to_target_communication_calls: int = 0
    draft_to_target_communicated_tokens: int = 0
    draft_to_target_communicated_bytes: int = 0
    overlap_iterations: int = 0
    parallel_draft_tokens: int = 0
    discarded_draft_tokens: int = 0
    target_bonus_tokens: int = 0

    @property
    def acceptance_rate(self) -> float:
        if self.proposed_draft_tokens == 0:
            return 0.0
        return self.accepted_draft_tokens / self.proposed_draft_tokens

    @property
    def tokens_per_second(self) -> float:
        if self.elapsed_seconds <= 0:
            return float("inf")
        return len(self.token_ids) / self.elapsed_seconds


@dataclass
class _DraftBlock:
    token_ids: list[int]
    token_tensors: list[torch.Tensor]
    forward_calls: int
    cache: Any = None
    next_token: int | None = None
    next_token_tensor: torch.Tensor | None = None


@dataclass
class _TargetVerification:
    predictions: list[int]
    next_token: int
    cache: Any = None


class SpeculativeDecoder:
    """Greedy speculative decoding with the two models on separate devices.

    The implementation supports two cache policies:

    - ``use_kv_cache=True`` reuses and rolls back Transformers ``Cache`` objects.
    - ``use_kv_cache=False`` recomputes the complete prefix on every forward.

    Parallel execution is the default: while the target verifies one proposal
    block, the draft model produces the next block on its own worker/device.
    The original serial algorithm remains available as an experiment control.

    The target model is the source of truth. Speculative output must therefore be
    token-identical to target-only greedy output, apart from possible numerical
    differences in the underlying model kernels.
    """

    def __init__(
        self,
        draft_model: Any,
        target_model: Any,
        draft_device: str | torch.device,
        target_device: str | torch.device,
        eos_token_ids: int | Iterable[int] | None,
        tokenizer_vocab_size: int | None = None,
    ) -> None:
        self.draft_model = draft_model
        self.target_model = target_model
        self.draft_device = torch.device(draft_device)
        self.target_device = torch.device(target_device)
        self.tokenizer_vocab_size = tokenizer_vocab_size
        if tokenizer_vocab_size is not None and tokenizer_vocab_size <= 0:
            raise ValueError("tokenizer_vocab_size must be positive")

        if eos_token_ids is None:
            self.eos_token_ids: frozenset[int] = frozenset()
        elif isinstance(eos_token_ids, int):
            self.eos_token_ids = frozenset({eos_token_ids})
        else:
            self.eos_token_ids = frozenset(int(token_id) for token_id in eos_token_ids)

        self.draft_model.eval()
        self.target_model.eval()
        self._parallel_draft_model = self.draft_model
        self.draft_compiled = False
        # One persistent worker per model mirrors PEARL's independently driven
        # draft and target device groups without requiring a custom model engine.
        self._draft_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="specdecode-draft"
        )
        self._target_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="specdecode-target"
        )
        self.draft_to_target_peer_access = (
            self.draft_device.type == "cuda"
            and self.target_device.type == "cuda"
            and self.draft_device != self.target_device
            and self.draft_device.index is not None
            and self.target_device.index is not None
            and torch.cuda.is_available()
            and torch.cuda.can_device_access_peer(
                self.draft_device.index, self.target_device.index
            )
        )

    def enable_parallel_draft_compile(self) -> None:
        """Compile the hot one-token cached draft path without CUDA Graphs.

        DynamicCache retains tensors returned by each invocation, which is not
        compatible with Inductor's automatic CUDA Graph output-buffer reuse.
        Disabling Triton CUDA Graphs keeps the compiled kernels while preserving
        cache correctness. Compilation remains lazy and happens during warmup.
        """

        if self.draft_device.type != "cuda":
            raise ValueError("Draft compilation is only supported on CUDA")
        if self.draft_compiled:
            return
        self._parallel_draft_model = torch.compile(
            self.draft_model,
            dynamic=True,
            fullgraph=False,
            options={"triton.cudagraphs": False},
        )
        self.draft_compiled = True

    @staticmethod
    def _device_context(device: torch.device) -> Any:
        if device.type == "cuda":
            return torch.cuda.device(device)
        return nullcontext()

    @staticmethod
    def _validate_request(
        prompt_token_ids: list[int], max_new_tokens: int, draft_length: int | None = None
    ) -> None:
        if not prompt_token_ids:
            raise ValueError("prompt_token_ids must not be empty")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if draft_length is not None and draft_length <= 0:
            raise ValueError("draft_length must be positive")

    @staticmethod
    def _input_tensor(token_ids: list[int], device: torch.device) -> torch.Tensor:
        return torch.tensor([token_ids], dtype=torch.long, device=device)

    def _valid_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if self.tokenizer_vocab_size is None:
            return logits
        if logits.shape[-1] < self.tokenizer_vocab_size:
            raise ValueError(
                "Model logits are smaller than the tokenizer vocabulary: "
                f"{logits.shape[-1]} < {self.tokenizer_vocab_size}"
            )
        return logits[..., : self.tokenizer_vocab_size]

    def _last_argmax(self, logits: torch.Tensor) -> int:
        return int(
            torch.argmax(self._valid_logits(logits)[0, -1], dim=-1).item()
        )

    def _last_argmax_with_tensor(
        self, logits: torch.Tensor
    ) -> tuple[int, torch.Tensor]:
        token_tensor = torch.argmax(self._valid_logits(logits)[0, -1], dim=-1)
        return int(token_tensor.item()), token_tensor

    def _last_argmax_tensor(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.argmax(self._valid_logits(logits)[0, -1], dim=-1)

    def _sequence_argmax(self, logits: torch.Tensor) -> list[int]:
        return torch.argmax(self._valid_logits(logits)[0], dim=-1).tolist()

    def _is_eos(self, token_id: int, ignore_eos: bool) -> bool:
        return not ignore_eos and token_id in self.eos_token_ids

    def _synchronize(self) -> None:
        seen: set[torch.device] = set()
        for device in (self.draft_device, self.target_device):
            if device.type == "cuda" and device not in seen:
                torch.cuda.synchronize(device)
                seen.add(device)

    def _transfer_draft_tokens(
        self, proposal_tensors: list[torch.Tensor]
    ) -> tuple[torch.Tensor, float]:
        """Copy one proposal block from the draft device to the target device.

        Source readiness and any previous target work are synchronized before
        starting the communication timer, so the reported interval contains the
        cross-device copy and its completion, but not draft-model computation.
        """

        if not proposal_tensors:
            raise ValueError("proposal_tensors must not be empty")
        source_tokens = torch.stack(proposal_tensors).reshape(1, -1)

        if self.draft_device == self.target_device:
            return source_tokens.to(self.target_device), 0.0

        if self.draft_device.type == "cuda":
            torch.cuda.synchronize(self.draft_device)
        if self.target_device.type == "cuda":
            torch.cuda.synchronize(self.target_device)

        started_at = perf_counter()
        target_tokens = source_tokens.to(
            self.target_device,
            non_blocking=(
                self.draft_device.type == "cuda"
                and self.target_device.type == "cuda"
            ),
        )
        if self.target_device.type == "cuda":
            torch.cuda.synchronize(self.target_device)
        if self.draft_device.type == "cuda":
            torch.cuda.synchronize(self.draft_device)
        elapsed = perf_counter() - started_at
        return target_tokens, elapsed

    @staticmethod
    def _crop_cache(cache: Any, length: int) -> None:
        if cache is None or not hasattr(cache, "crop"):
            raise TypeError(
                "KV-cache mode requires a Transformers Cache-compatible object with crop()."
            )
        cache.crop(length)

    @torch.inference_mode()
    def generate_target(
        self,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        *,
        use_kv_cache: bool,
        ignore_eos: bool = False,
    ) -> GenerationResult:
        """Run the target-only greedy baseline."""

        self._validate_request(prompt_token_ids, max_new_tokens)
        committed = list(prompt_token_ids)
        generated: list[int] = []
        target_forward_calls = 0
        stop_reason = "max_new_tokens"

        self._synchronize()
        started_at = perf_counter()

        if use_kv_cache:
            output = self.target_model(
                input_ids=self._input_tensor(committed, self.target_device),
                use_cache=True,
                logits_to_keep=1,
            )
            target_forward_calls += 1
            cache = output.past_key_values
            next_token = self._last_argmax(output.logits)

            while len(generated) < max_new_tokens:
                generated.append(next_token)
                committed.append(next_token)
                if self._is_eos(next_token, ignore_eos):
                    stop_reason = "eos"
                    break
                if len(generated) == max_new_tokens:
                    break

                output = self.target_model(
                    input_ids=self._input_tensor([next_token], self.target_device),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                target_forward_calls += 1
                cache = output.past_key_values
                next_token = self._last_argmax(output.logits)
        else:
            while len(generated) < max_new_tokens:
                output = self.target_model(
                    input_ids=self._input_tensor(committed, self.target_device),
                    use_cache=False,
                    logits_to_keep=1,
                )
                target_forward_calls += 1
                next_token = self._last_argmax(output.logits)
                generated.append(next_token)
                committed.append(next_token)
                if self._is_eos(next_token, ignore_eos):
                    stop_reason = "eos"
                    break

        self._synchronize()
        elapsed = perf_counter() - started_at
        return GenerationResult(
            token_ids=generated,
            elapsed_seconds=elapsed,
            stop_reason=stop_reason,
            target_forward_calls=target_forward_calls,
        )

    @torch.inference_mode()
    def generate_speculative(
        self,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        draft_length: int,
        *,
        use_kv_cache: bool,
        ignore_eos: bool = False,
        execution_mode: Literal["parallel", "serial"] = "parallel",
        parallel_lookahead_tokens: int | None = None,
    ) -> GenerationResult:
        """Run greedy speculative decoding with a fixed proposal length.

        The complete request stays on the speculative path regardless of its
        running acceptance rate. This keeps timing directly comparable with the
        independently measured target-only autoregressive baseline.
        """

        self._validate_request(prompt_token_ids, max_new_tokens, draft_length)
        if execution_mode not in {"parallel", "serial"}:
            raise ValueError("execution_mode must be 'parallel' or 'serial'")
        if parallel_lookahead_tokens is not None and parallel_lookahead_tokens <= 0:
            raise ValueError("parallel_lookahead_tokens must be positive")
        if execution_mode == "parallel":
            lookahead_tokens = parallel_lookahead_tokens or draft_length
            if use_kv_cache:
                return self._generate_parallel_speculative_with_cache(
                    prompt_token_ids,
                    max_new_tokens,
                    draft_length,
                    ignore_eos,
                    lookahead_tokens,
                )
            return self._generate_parallel_speculative_without_cache(
                prompt_token_ids,
                max_new_tokens,
                draft_length,
                ignore_eos,
                lookahead_tokens,
            )
        if use_kv_cache:
            return self._generate_speculative_with_cache(
                prompt_token_ids, max_new_tokens, draft_length, ignore_eos
            )
        return self._generate_speculative_without_cache(
            prompt_token_ids, max_new_tokens, draft_length, ignore_eos
        )

    def _verify(
        self,
        proposals: list[int],
        target_predictions: list[int],
        ignore_eos: bool,
    ) -> tuple[int, list[int], bool, bool]:
        """Return accepted count, emitted tokens, terminal flag, and mismatch flag."""

        accepted = 0
        emitted: list[int] = []
        terminal = False
        mismatch = False

        for proposal, target_token in zip(proposals, target_predictions, strict=True):
            if proposal == target_token:
                accepted += 1
                emitted.append(proposal)
                if self._is_eos(proposal, ignore_eos):
                    terminal = True
                    break
            else:
                mismatch = True
                emitted.append(target_token)
                terminal = self._is_eos(target_token, ignore_eos)
                break

        return accepted, emitted, terminal, mismatch

    @torch.inference_mode()
    def _prefill_draft_with_cache(
        self, committed: list[int]
    ) -> tuple[Any, int | None, torch.Tensor]:
        with self._device_context(self.draft_device):
            output = self.draft_model(
                input_ids=self._input_tensor(committed, self.draft_device),
                use_cache=True,
                logits_to_keep=1,
            )
            return (
                output.past_key_values,
                None,
                self._last_argmax_tensor(output.logits),
            )

    @torch.inference_mode()
    def _prefill_target_with_cache(self, committed: list[int]) -> tuple[Any, int]:
        with self._device_context(self.target_device):
            output = self.target_model(
                input_ids=self._input_tensor(committed, self.target_device),
                use_cache=True,
                logits_to_keep=1,
            )
            return output.past_key_values, self._last_argmax(output.logits)

    @torch.inference_mode()
    def _draft_block_with_cache(
        self,
        cache: Any,
        next_token: int | None,
        next_token_tensor: torch.Tensor,
        proposal_limit: int,
        ignore_eos: bool,
    ) -> _DraftBlock:
        proposals: list[int] = []
        proposal_tensors: list[torch.Tensor] = []
        forward_calls = 0

        with self._device_context(self.draft_device):
            for _ in range(proposal_limit):
                proposal_tensors.append(next_token_tensor)

                output = self._parallel_draft_model(
                    input_ids=next_token_tensor.reshape(1, 1),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                forward_calls += 1
                cache = output.past_key_values
                next_token_tensor = self._last_argmax_tensor(output.logits)

            # Keep the autoregressive chain entirely on the draft GPU and pay
            # for one host synchronization per block instead of one per token.
            proposals = torch.stack(proposal_tensors).tolist()

        return _DraftBlock(
            token_ids=proposals,
            token_tensors=proposal_tensors,
            forward_calls=forward_calls,
            cache=cache,
            next_token=None,
            next_token_tensor=next_token_tensor,
        )

    @torch.inference_mode()
    def _advance_draft_cache(
        self, cache: Any, token_id: int
    ) -> tuple[Any, int | None, torch.Tensor]:
        with self._device_context(self.draft_device):
            output = self._parallel_draft_model(
                input_ids=self._input_tensor([token_id], self.draft_device),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            return (
                output.past_key_values,
                None,
                self._last_argmax_tensor(output.logits),
            )

    @staticmethod
    def _merge_draft_blocks(first: _DraftBlock, second: _DraftBlock) -> _DraftBlock:
        """Combine a parallel partial lookahead with its synchronous remainder."""

        return _DraftBlock(
            token_ids=[*first.token_ids, *second.token_ids],
            token_tensors=[*first.token_tensors, *second.token_tensors],
            forward_calls=first.forward_calls + second.forward_calls,
            cache=second.cache,
            next_token=second.next_token,
            next_token_tensor=second.next_token_tensor,
        )

    @staticmethod
    def _drop_draft_prefix(block: _DraftBlock, count: int) -> _DraftBlock:
        """Consume already committed tokens while retaining the advanced state."""

        return _DraftBlock(
            token_ids=block.token_ids[count:],
            token_tensors=block.token_tensors[count:],
            forward_calls=block.forward_calls,
            cache=block.cache,
            next_token=block.next_token,
            next_token_tensor=block.next_token_tensor,
        )

    @torch.inference_mode()
    def _target_block_with_cache(
        self,
        cache: Any,
        target_next: int,
        target_pending: int | None,
        target_proposals: torch.Tensor,
    ) -> _TargetVerification:
        with self._device_context(self.target_device):
            target_inputs = target_proposals
            if target_pending is not None:
                target_inputs = torch.cat(
                    [
                        self._input_tensor([target_pending], self.target_device),
                        target_proposals,
                    ],
                    dim=1,
                )
            output = self.target_model(
                input_ids=target_inputs,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=target_inputs.shape[1],
            )
            output_tokens = self._sequence_argmax(output.logits)
            predictions = (
                [target_next, *output_tokens]
                if target_pending is None
                else output_tokens
            )
            return _TargetVerification(
                predictions=predictions[: target_proposals.shape[1]],
                next_token=output_tokens[-1],
                cache=output.past_key_values,
            )

    @torch.inference_mode()
    def _draft_block_without_cache(
        self,
        prefix: list[int],
        proposal_limit: int,
        ignore_eos: bool,
    ) -> _DraftBlock:
        proposals: list[int] = []
        proposal_tensors: list[torch.Tensor] = []

        with self._device_context(self.draft_device):
            input_ids = self._input_tensor(prefix, self.draft_device)
            for _ in range(proposal_limit):
                output = self.draft_model(
                    input_ids=input_ids,
                    use_cache=False,
                    logits_to_keep=1,
                )
                proposal_tensor = self._last_argmax_tensor(output.logits)
                proposal_tensors.append(proposal_tensor)
                input_ids = torch.cat(
                    [input_ids, proposal_tensor.reshape(1, 1)], dim=1
                )

            proposals = torch.stack(proposal_tensors).tolist()

        return _DraftBlock(
            token_ids=proposals,
            token_tensors=proposal_tensors,
            forward_calls=len(proposals),
        )

    @torch.inference_mode()
    def _target_block_without_cache(
        self, committed: list[int], target_proposals: torch.Tensor
    ) -> _TargetVerification:
        with self._device_context(self.target_device):
            target_inputs = torch.cat(
                [
                    self._input_tensor(committed, self.target_device),
                    target_proposals,
                ],
                dim=1,
            )
            output = self.target_model(
                input_ids=target_inputs,
                use_cache=False,
                logits_to_keep=target_proposals.shape[1] + 1,
            )
            predictions = self._sequence_argmax(output.logits)
            proposal_count = target_proposals.shape[1]
            return _TargetVerification(
                predictions=predictions[:proposal_count],
                next_token=predictions[proposal_count],
            )

    def _generate_parallel_speculative_with_cache(
        self,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        draft_length: int,
        ignore_eos: bool,
        parallel_lookahead_tokens: int,
    ) -> GenerationResult:
        committed = list(prompt_token_ids)
        generated: list[int] = []
        accepted_total = 0
        proposed_total = 0
        iterations = 0
        draft_forward_calls = 0
        target_forward_calls = 0
        stop_reason = "max_new_tokens"
        communication_seconds = 0.0
        communication_calls = 0
        communicated_tokens = 0
        communicated_bytes = 0
        overlap_iterations = 0
        parallel_draft_tokens = 0
        discarded_draft_tokens = 0
        target_bonus_tokens = 0

        self._synchronize()
        started_at = perf_counter()

        draft_prefill = self._draft_executor.submit(
            self._prefill_draft_with_cache, list(committed)
        )
        target_prefill = self._target_executor.submit(
            self._prefill_target_with_cache, list(committed)
        )
        draft_cache, draft_next, draft_next_tensor = draft_prefill.result()
        target_cache, target_next = target_prefill.result()
        draft_forward_calls += 1
        target_forward_calls += 1
        target_pending: int | None = None

        current = self._draft_executor.submit(
            self._draft_block_with_cache,
            draft_cache,
            draft_next,
            draft_next_tensor,
            min(draft_length, max_new_tokens),
            ignore_eos,
        ).result()
        draft_forward_calls += current.forward_calls
        draft_cache = current.cache
        draft_next = current.next_token
        draft_next_tensor = current.next_token_tensor

        while len(generated) < max_new_tokens:
            iterations += 1
            prefix_length = len(committed)
            target_proposals, communication_elapsed = self._transfer_draft_tokens(
                current.token_tensors
            )
            communication_seconds += communication_elapsed
            communication_calls += 1
            communicated_tokens += target_proposals.numel()
            communicated_bytes += (
                target_proposals.numel() * target_proposals.element_size()
            )

            target_future = self._target_executor.submit(
                self._target_block_with_cache,
                target_cache,
                target_next,
                target_pending,
                target_proposals,
            )

            remaining_after_accept = (
                max_new_tokens - len(generated) - len(current.token_ids)
            )
            can_look_ahead = (
                remaining_after_accept > 0
                and not any(
                    self._is_eos(token_id, ignore_eos)
                    for token_id in current.token_ids
                )
            )
            lookahead_future = None
            next_block_length = min(draft_length, remaining_after_accept)
            if can_look_ahead:
                if draft_next_tensor is None:
                    raise RuntimeError("Cached draft state has no next-token prediction")
                overlap_iterations += 1
                lookahead_future = self._draft_executor.submit(
                    self._draft_block_with_cache,
                    draft_cache,
                    draft_next,
                    draft_next_tensor,
                    min(parallel_lookahead_tokens, next_block_length),
                    ignore_eos,
                )

            verification = target_future.result()
            target_forward_calls += 1
            target_cache = verification.cache
            target_pending = None
            accepted, emitted, terminal, mismatch = self._verify(
                current.token_ids, verification.predictions, ignore_eos
            )
            accepted_total += accepted
            proposed_total += len(current.token_ids)

            remaining = max_new_tokens - len(generated)
            emitted = emitted[:remaining]
            generated.extend(emitted)
            committed.extend(emitted)

            lookahead = (
                lookahead_future.result() if lookahead_future is not None else None
            )
            if lookahead is not None:
                draft_forward_calls += lookahead.forward_calls
                parallel_draft_tokens += len(lookahead.token_ids)

            if terminal:
                stop_reason = "eos"
                if lookahead is not None:
                    discarded_draft_tokens += len(lookahead.token_ids)
                break
            if len(generated) == max_new_tokens:
                if lookahead is not None:
                    discarded_draft_tokens += len(lookahead.token_ids)
                break

            if mismatch:
                if lookahead is not None:
                    discarded_draft_tokens += len(lookahead.token_ids)
                    draft_cache = lookahead.cache
                self._crop_cache(draft_cache, prefix_length + accepted)
                self._crop_cache(target_cache, prefix_length + accepted)

                correction = emitted[-1]
                draft_cache, draft_next, draft_next_tensor = (
                    self._draft_executor.submit(
                        self._advance_draft_cache, draft_cache, correction
                    ).result()
                )
                draft_forward_calls += 1
                target_pending = correction
                current = self._draft_executor.submit(
                    self._draft_block_with_cache,
                    draft_cache,
                    draft_next,
                    draft_next_tensor,
                    min(draft_length, max_new_tokens - len(generated)),
                    ignore_eos,
                ).result()
                draft_forward_calls += current.forward_calls
                draft_cache = current.cache
                draft_next = current.next_token
                draft_next_tensor = current.next_token_tensor
                continue

            if lookahead is None:
                raise RuntimeError("Parallel pipeline ended without a lookahead block")

            # A fully accepted block exposes one exact target prediction for
            # free. Commit that bonus token just like canonical speculative
            # decoding, then reconcile the concurrently drafted next block.
            bonus_token = verification.next_token
            generated.append(bonus_token)
            committed.append(bonus_token)
            target_bonus_tokens += 1
            target_pending = bonus_token

            bonus_matched_lookahead = lookahead.token_ids[0] == bonus_token
            if bonus_matched_lookahead:
                current = self._drop_draft_prefix(lookahead, 1)
            else:
                discarded_draft_tokens += len(lookahead.token_ids)
                draft_cache = lookahead.cache
                self._crop_cache(
                    draft_cache, prefix_length + len(current.token_ids)
                )
                current = _DraftBlock([], [], 0, cache=draft_cache)

            if self._is_eos(bonus_token, ignore_eos):
                stop_reason = "eos"
                discarded_draft_tokens += len(current.token_ids)
                break
            if len(generated) == max_new_tokens:
                discarded_draft_tokens += len(current.token_ids)
                break

            next_block_length = min(
                draft_length, max_new_tokens - len(generated)
            )
            if not current.token_ids:
                if bonus_matched_lookahead:
                    draft_cache = current.cache
                    draft_next = current.next_token
                    draft_next_tensor = current.next_token_tensor
                else:
                    draft_cache, draft_next, draft_next_tensor = (
                        self._draft_executor.submit(
                            self._advance_draft_cache, draft_cache, bonus_token
                        ).result()
                    )
                    draft_forward_calls += 1
                current = self._draft_executor.submit(
                    self._draft_block_with_cache,
                    draft_cache,
                    draft_next,
                    draft_next_tensor,
                    next_block_length,
                    ignore_eos,
                ).result()
                draft_forward_calls += current.forward_calls
            if len(current.token_ids) < next_block_length:
                if current.next_token_tensor is None:
                    raise RuntimeError("Partial lookahead has no next-token prediction")
                extension = self._draft_executor.submit(
                    self._draft_block_with_cache,
                    current.cache,
                    current.next_token,
                    current.next_token_tensor,
                    next_block_length - len(current.token_ids),
                    ignore_eos,
                ).result()
                draft_forward_calls += extension.forward_calls
                current = self._merge_draft_blocks(current, extension)
            draft_cache = current.cache
            draft_next = current.next_token
            draft_next_tensor = current.next_token_tensor
            target_next = verification.next_token

        self._synchronize()
        elapsed = perf_counter() - started_at
        return GenerationResult(
            token_ids=generated,
            elapsed_seconds=elapsed,
            stop_reason=stop_reason,
            accepted_draft_tokens=accepted_total,
            proposed_draft_tokens=proposed_total,
            iterations=iterations,
            draft_forward_calls=draft_forward_calls,
            target_forward_calls=target_forward_calls,
            draft_to_target_communication_seconds=communication_seconds,
            draft_to_target_communication_calls=communication_calls,
            draft_to_target_communicated_tokens=communicated_tokens,
            draft_to_target_communicated_bytes=communicated_bytes,
            overlap_iterations=overlap_iterations,
            parallel_draft_tokens=parallel_draft_tokens,
            discarded_draft_tokens=discarded_draft_tokens,
            target_bonus_tokens=target_bonus_tokens,
        )

    def _generate_parallel_speculative_without_cache(
        self,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        draft_length: int,
        ignore_eos: bool,
        parallel_lookahead_tokens: int,
    ) -> GenerationResult:
        committed = list(prompt_token_ids)
        generated: list[int] = []
        accepted_total = 0
        proposed_total = 0
        iterations = 0
        draft_forward_calls = 0
        target_forward_calls = 0
        stop_reason = "max_new_tokens"
        communication_seconds = 0.0
        communication_calls = 0
        communicated_tokens = 0
        communicated_bytes = 0
        overlap_iterations = 0
        parallel_draft_tokens = 0
        discarded_draft_tokens = 0
        target_bonus_tokens = 0

        self._synchronize()
        started_at = perf_counter()

        current = self._draft_executor.submit(
            self._draft_block_without_cache,
            list(committed),
            min(draft_length, max_new_tokens),
            ignore_eos,
        ).result()
        draft_forward_calls += current.forward_calls

        while len(generated) < max_new_tokens:
            iterations += 1
            target_proposals, communication_elapsed = self._transfer_draft_tokens(
                current.token_tensors
            )
            communication_seconds += communication_elapsed
            communication_calls += 1
            communicated_tokens += target_proposals.numel()
            communicated_bytes += (
                target_proposals.numel() * target_proposals.element_size()
            )

            target_future = self._target_executor.submit(
                self._target_block_without_cache,
                list(committed),
                target_proposals,
            )
            remaining_after_accept = (
                max_new_tokens - len(generated) - len(current.token_ids)
            )
            can_look_ahead = (
                remaining_after_accept > 0
                and not any(
                    self._is_eos(token_id, ignore_eos)
                    for token_id in current.token_ids
                )
            )
            lookahead_future = None
            next_block_length = min(draft_length, remaining_after_accept)
            if can_look_ahead:
                overlap_iterations += 1
                lookahead_future = self._draft_executor.submit(
                    self._draft_block_without_cache,
                    committed + current.token_ids,
                    min(parallel_lookahead_tokens, next_block_length),
                    ignore_eos,
                )

            verification = target_future.result()
            target_forward_calls += 1
            accepted, emitted, terminal, mismatch = self._verify(
                current.token_ids, verification.predictions, ignore_eos
            )
            accepted_total += accepted
            proposed_total += len(current.token_ids)

            remaining = max_new_tokens - len(generated)
            emitted = emitted[:remaining]
            generated.extend(emitted)
            committed.extend(emitted)

            lookahead = (
                lookahead_future.result() if lookahead_future is not None else None
            )
            if lookahead is not None:
                draft_forward_calls += lookahead.forward_calls
                parallel_draft_tokens += len(lookahead.token_ids)

            if terminal:
                stop_reason = "eos"
                if lookahead is not None:
                    discarded_draft_tokens += len(lookahead.token_ids)
                break
            if len(generated) == max_new_tokens:
                if lookahead is not None:
                    discarded_draft_tokens += len(lookahead.token_ids)
                break

            if mismatch:
                if lookahead is not None:
                    discarded_draft_tokens += len(lookahead.token_ids)
                current = self._draft_executor.submit(
                    self._draft_block_without_cache,
                    list(committed),
                    min(draft_length, max_new_tokens - len(generated)),
                    ignore_eos,
                ).result()
                draft_forward_calls += current.forward_calls
                continue

            if lookahead is None:
                raise RuntimeError("Parallel pipeline ended without a lookahead block")

            bonus_token = verification.next_token
            generated.append(bonus_token)
            committed.append(bonus_token)
            target_bonus_tokens += 1

            if lookahead.token_ids[0] == bonus_token:
                current = self._drop_draft_prefix(lookahead, 1)
            else:
                discarded_draft_tokens += len(lookahead.token_ids)
                current = _DraftBlock([], [], 0)

            if self._is_eos(bonus_token, ignore_eos):
                stop_reason = "eos"
                discarded_draft_tokens += len(current.token_ids)
                break
            if len(generated) == max_new_tokens:
                discarded_draft_tokens += len(current.token_ids)
                break

            next_block_length = min(
                draft_length, max_new_tokens - len(generated)
            )
            if not current.token_ids:
                current = self._draft_executor.submit(
                    self._draft_block_without_cache,
                    list(committed),
                    next_block_length,
                    ignore_eos,
                ).result()
                draft_forward_calls += current.forward_calls
            if len(current.token_ids) < next_block_length:
                extension = self._draft_executor.submit(
                    self._draft_block_without_cache,
                    committed + current.token_ids,
                    next_block_length - len(current.token_ids),
                    ignore_eos,
                ).result()
                draft_forward_calls += extension.forward_calls
                current = self._merge_draft_blocks(current, extension)

        self._synchronize()
        elapsed = perf_counter() - started_at
        return GenerationResult(
            token_ids=generated,
            elapsed_seconds=elapsed,
            stop_reason=stop_reason,
            accepted_draft_tokens=accepted_total,
            proposed_draft_tokens=proposed_total,
            iterations=iterations,
            draft_forward_calls=draft_forward_calls,
            target_forward_calls=target_forward_calls,
            draft_to_target_communication_seconds=communication_seconds,
            draft_to_target_communication_calls=communication_calls,
            draft_to_target_communicated_tokens=communicated_tokens,
            draft_to_target_communicated_bytes=communicated_bytes,
            overlap_iterations=overlap_iterations,
            parallel_draft_tokens=parallel_draft_tokens,
            discarded_draft_tokens=discarded_draft_tokens,
            target_bonus_tokens=target_bonus_tokens,
        )

    def _generate_speculative_with_cache(
        self,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        draft_length: int,
        ignore_eos: bool,
    ) -> GenerationResult:
        committed = list(prompt_token_ids)
        generated: list[int] = []
        accepted_total = 0
        proposed_total = 0
        iterations = 0
        draft_forward_calls = 0
        target_forward_calls = 0
        stop_reason = "max_new_tokens"
        communication_seconds = 0.0
        communication_calls = 0
        communicated_tokens = 0
        communicated_bytes = 0

        self._synchronize()
        started_at = perf_counter()

        draft_output = self.draft_model(
            input_ids=self._input_tensor(committed, self.draft_device),
            use_cache=True,
            logits_to_keep=1,
        )
        draft_forward_calls += 1
        draft_cache = draft_output.past_key_values
        draft_next, draft_next_tensor = self._last_argmax_with_tensor(
            draft_output.logits
        )

        target_output = self.target_model(
            input_ids=self._input_tensor(committed, self.target_device),
            use_cache=True,
            logits_to_keep=1,
        )
        target_forward_calls += 1
        target_cache = target_output.past_key_values
        target_next = self._last_argmax(target_output.logits)
        target_pending: int | None = None

        while len(generated) < max_new_tokens:
            iterations += 1
            prefix_length = len(committed)
            proposal_limit = min(draft_length, max_new_tokens - len(generated))
            proposals: list[int] = []
            proposal_tensors: list[torch.Tensor] = []

            for _ in range(proposal_limit):
                proposal = draft_next
                proposals.append(proposal)
                proposal_tensors.append(draft_next_tensor)

                # An EOS proposal still has to be verified, but there is no reason
                # to draft tokens after it.
                if self._is_eos(proposal, ignore_eos):
                    break
                # The final proposal is intentionally left out of the draft cache.
                # Once verification is known, it can be processed together with a
                # target bonus token, or discarded without a useless forward.
                if len(proposals) == proposal_limit:
                    break

                draft_output = self.draft_model(
                    input_ids=self._input_tensor([proposal], self.draft_device),
                    past_key_values=draft_cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                draft_forward_calls += 1
                draft_cache = draft_output.past_key_values
                draft_next, draft_next_tensor = self._last_argmax_with_tensor(
                    draft_output.logits
                )

            target_proposals, communication_elapsed = self._transfer_draft_tokens(
                proposal_tensors
            )
            communication_seconds += communication_elapsed
            communication_calls += 1
            communicated_tokens += target_proposals.numel()
            communicated_bytes += (
                target_proposals.numel() * target_proposals.element_size()
            )
            target_inputs = target_proposals
            if target_pending is not None:
                target_inputs = torch.cat(
                    [
                        self._input_tensor(
                            [target_pending], self.target_device
                        ),
                        target_proposals,
                    ],
                    dim=1,
                )
            target_output = self.target_model(
                input_ids=target_inputs,
                past_key_values=target_cache,
                use_cache=True,
                logits_to_keep=target_inputs.shape[1],
            )
            target_forward_calls += 1
            target_cache = target_output.past_key_values
            target_output_tokens = self._sequence_argmax(target_output.logits)
            target_predictions = (
                [target_next, *target_output_tokens]
                if target_pending is None
                else target_output_tokens
            )
            target_pending = None

            accepted, emitted, terminal, mismatch = self._verify(
                proposals, target_predictions[: len(proposals)], ignore_eos
            )
            accepted_total += accepted
            proposed_total += len(proposals)

            remaining = max_new_tokens - len(generated)
            emitted = emitted[:remaining]
            generated.extend(emitted)
            committed.extend(emitted)

            if terminal:
                stop_reason = "eos"
                break
            if len(generated) == max_new_tokens:
                break

            if mismatch:
                correction = emitted[-1]
                cache_length = prefix_length + accepted
                self._crop_cache(draft_cache, cache_length)
                self._crop_cache(target_cache, cache_length)

                draft_output = self.draft_model(
                    input_ids=self._input_tensor([correction], self.draft_device),
                    past_key_values=draft_cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                draft_forward_calls += 1
                draft_cache = draft_output.past_key_values
                draft_next, draft_next_tensor = self._last_argmax_with_tensor(
                    draft_output.logits
                )

                # Keep the correction out of the target cache. The next verify
                # call consumes [correction, proposals...] in a single forward.
                target_pending = correction
                continue

            # All proposals were accepted. The final verification logit provides
            # one extra target token, which is the source of speculative speedup.
            extra_token = target_predictions[len(proposals)]
            generated.append(extra_token)
            committed.append(extra_token)
            if self._is_eos(extra_token, ignore_eos):
                stop_reason = "eos"
                break
            if len(generated) == max_new_tokens:
                break

            # The draft cache is missing its last proposal. Process that proposal
            # and the bonus together, leaving the cache at the committed prefix.
            draft_output = self.draft_model(
                input_ids=self._input_tensor(
                    [proposals[-1], extra_token], self.draft_device
                ),
                past_key_values=draft_cache,
                use_cache=True,
                logits_to_keep=1,
            )
            draft_forward_calls += 1
            draft_cache = draft_output.past_key_values
            draft_next, draft_next_tensor = self._last_argmax_with_tensor(
                draft_output.logits
            )

            # As with a correction, defer the target's bonus-token update and
            # fuse it into the next verification call.
            target_pending = extra_token

        self._synchronize()
        elapsed = perf_counter() - started_at
        return GenerationResult(
            token_ids=generated,
            elapsed_seconds=elapsed,
            stop_reason=stop_reason,
            accepted_draft_tokens=accepted_total,
            proposed_draft_tokens=proposed_total,
            iterations=iterations,
            draft_forward_calls=draft_forward_calls,
            target_forward_calls=target_forward_calls,
            draft_to_target_communication_seconds=communication_seconds,
            draft_to_target_communication_calls=communication_calls,
            draft_to_target_communicated_tokens=communicated_tokens,
            draft_to_target_communicated_bytes=communicated_bytes,
        )

    def _generate_speculative_without_cache(
        self,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        draft_length: int,
        ignore_eos: bool,
    ) -> GenerationResult:
        committed = list(prompt_token_ids)
        generated: list[int] = []
        accepted_total = 0
        proposed_total = 0
        iterations = 0
        draft_forward_calls = 0
        target_forward_calls = 0
        stop_reason = "max_new_tokens"
        communication_seconds = 0.0
        communication_calls = 0
        communicated_tokens = 0
        communicated_bytes = 0

        self._synchronize()
        started_at = perf_counter()

        while len(generated) < max_new_tokens:
            iterations += 1
            proposal_limit = min(draft_length, max_new_tokens - len(generated))
            proposals: list[int] = []
            proposal_tensors: list[torch.Tensor] = []

            for _ in range(proposal_limit):
                draft_output = self.draft_model(
                    input_ids=self._input_tensor(committed + proposals, self.draft_device),
                    use_cache=False,
                    logits_to_keep=1,
                )
                draft_forward_calls += 1
                proposal, proposal_tensor = self._last_argmax_with_tensor(
                    draft_output.logits
                )
                proposals.append(proposal)
                proposal_tensors.append(proposal_tensor)
                if self._is_eos(proposal, ignore_eos):
                    break

            target_proposals, communication_elapsed = self._transfer_draft_tokens(
                proposal_tensors
            )
            communication_seconds += communication_elapsed
            communication_calls += 1
            communicated_tokens += target_proposals.numel()
            communicated_bytes += (
                target_proposals.numel() * target_proposals.element_size()
            )
            target_inputs = torch.cat(
                [
                    self._input_tensor(committed, self.target_device),
                    target_proposals,
                ],
                dim=1,
            )
            target_output = self.target_model(
                input_ids=target_inputs,
                use_cache=False,
                logits_to_keep=len(proposals) + 1,
            )
            target_forward_calls += 1
            all_target_predictions = self._sequence_argmax(target_output.logits)
            target_predictions = all_target_predictions[: len(proposals)]

            accepted, emitted, terminal, mismatch = self._verify(
                proposals, target_predictions, ignore_eos
            )
            accepted_total += accepted
            proposed_total += len(proposals)

            remaining = max_new_tokens - len(generated)
            emitted = emitted[:remaining]
            generated.extend(emitted)
            committed.extend(emitted)

            if terminal:
                stop_reason = "eos"
                break
            if len(generated) == max_new_tokens:
                break

            if not mismatch:
                extra_token = all_target_predictions[len(proposals)]
                generated.append(extra_token)
                committed.append(extra_token)
                if self._is_eos(extra_token, ignore_eos):
                    stop_reason = "eos"
                    break

        self._synchronize()
        elapsed = perf_counter() - started_at
        return GenerationResult(
            token_ids=generated,
            elapsed_seconds=elapsed,
            stop_reason=stop_reason,
            accepted_draft_tokens=accepted_total,
            proposed_draft_tokens=proposed_total,
            iterations=iterations,
            draft_forward_calls=draft_forward_calls,
            target_forward_calls=target_forward_calls,
            draft_to_target_communication_seconds=communication_seconds,
            draft_to_target_communication_calls=communication_calls,
            draft_to_target_communicated_tokens=communicated_tokens,
            draft_to_target_communicated_bytes=communicated_bytes,
        )
