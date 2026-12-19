from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from enum import Enum

from minivllm.sampling_params import SamplingParams


class SeqStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


_seq_counter = itertools.count()


class Sequence:
    """One request's state. The KV cache for its first `num_computed_tokens` tokens is valid."""

    def __init__(self, request_id: str, prompt_token_ids: list[int], params: SamplingParams, prompt: str | None = None):
        self.seq_id = next(_seq_counter)
        self.request_id = request_id
        self.prompt = prompt
        self.prompt_token_ids = list(prompt_token_ids)
        self.token_ids: list[int] = list(prompt_token_ids)  # prompt + generated
        self.params = params
        self.status = SeqStatus.WAITING
        self.finish_reason: str | None = None

        # paged KV cache bookkeeping
        self.block_table: list[int] = []
        self.num_computed_tokens = 0  # target-model KV entries that are valid
        self.num_draft_computed = 0  # draft-model KV entries that are valid (speculative decoding)
        self.block_hashes: list[int] = []  # chained hashes of full, computed blocks
        self.num_cached_tokens = 0  # prompt tokens served from the prefix cache at admission
        self.num_preemptions = 0

        # output / detokenization state
        self.output_text = ""
        self.sent_text_len = 0
        self.prefix_offset = 0
        self.read_offset = 0
        self.output_logprobs: list[dict] = []

        # metrics
        self.arrival_time = time.perf_counter()
        self.first_scheduled_time: float | None = None
        self.first_token_time: float | None = None
        self.finish_time: float | None = None
        self.num_spec_proposed = 0
        self.num_spec_accepted = 0

    # ------------------------------------------------------------------ helpers
    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def output_token_ids(self) -> list[int]:
        return self.token_ids[self.num_prompt_tokens :]

    @property
    def num_output_tokens(self) -> int:
        return len(self.token_ids) - len(self.prompt_token_ids)

    @property
    def is_finished(self) -> bool:
        return self.status == SeqStatus.FINISHED

    @property
    def in_decode(self) -> bool:
        """Only the newest token is missing from the KV cache (steady-state decode)."""
        return self.num_output_tokens > 0 and self.num_computed_tokens == self.num_tokens - 1

    def __repr__(self) -> str:
        return (
            f"Seq(id={self.seq_id}, req={self.request_id}, tokens={self.num_tokens}, "
            f"computed={self.num_computed_tokens}, blocks={len(self.block_table)}, {self.status.value})"
        )


@dataclass
class CompletionOutput:
    index: int
    text: str
    token_ids: list[int]
    finish_reason: str | None
    delta_text: str = ""
    delta_token_ids: list[int] = field(default_factory=list)
    logprobs: list[dict] | None = None


@dataclass
class RequestOutput:
    request_id: str
    prompt: str | None
    prompt_token_ids: list[int]
    outputs: list[CompletionOutput]
    finished: bool
    metrics: dict = field(default_factory=dict)
