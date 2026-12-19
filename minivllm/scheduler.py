"""Continuous-batching scheduler (iteration-level scheduling).

Every engine step the scheduler builds a fresh batch under two budgets:
`max_num_batched_tokens` (compute) and the free KV blocks (memory).

1. Running sequences go first, oldest first. A decode needs 1 token (1 + k with
   speculative decoding); a sequence in the middle of a chunked prefill takes as many
   prompt tokens as the budget allows. If the KV pool is exhausted, the newest running
   sequence is preempted: its blocks are freed and it goes back to the front of the
   waiting queue to be recomputed later (its full blocks usually survive in the prefix
   cache, so the recompute is cheap).
2. Waiting sequences are admitted in FIFO order while budget and blocks remain. Their
   cached prefix (if any) is attached first, so only the uncached suffix costs compute.
   With chunked prefill a long prompt is split across several steps.

So new requests join the batch at the next step instead of waiting for the whole
batch to finish, and finished ones leave immediately.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from minivllm.block_manager import BlockManager
from minivllm.sequence import Sequence, SeqStatus


@dataclass
class ScheduledSeq:
    seq: Sequence
    num_new_tokens: int  # tokens of `seq.token_ids` fed to the target model this step
    num_spec: int = 0  # speculative tokens to propose and verify on top (decode steps only)


@dataclass
class SchedulerOutput:
    scheduled: list[ScheduledSeq] = field(default_factory=list)
    preempted: list[Sequence] = field(default_factory=list)

    @property
    def num_batched_tokens(self) -> int:
        return sum(s.num_new_tokens + s.num_spec for s in self.scheduled)

    @property
    def is_empty(self) -> bool:
        return not self.scheduled


class Scheduler:
    def __init__(
        self,
        block_manager: BlockManager,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        max_model_len: int,
        enable_chunked_prefill: bool = True,
        num_spec_tokens: int = 0,
    ):
        self.bm = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_model_len = max_model_len
        self.chunked = enable_chunked_prefill
        self.num_spec_tokens = num_spec_tokens
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0

    # ------------------------------------------------------------------ queue ops
    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def finish(self, seq: Sequence, reason: str) -> None:
        seq.status = SeqStatus.FINISHED
        seq.finish_reason = reason
        seq.finish_time = time.perf_counter()
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)
        self.bm.free(seq)

    def abort(self, request_id: str) -> Sequence | None:
        for seq in list(self.running) + list(self.waiting):
            if seq.request_id == request_id:
                self.finish(seq, "abort")
                return seq
        return None

    def _preempt(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self.bm.free(seq)
        seq.num_computed_tokens = 0
        seq.num_draft_computed = 0
        seq.status = SeqStatus.WAITING
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)

    def _num_spec_for(self, seq: Sequence) -> int:
        if self.num_spec_tokens == 0 or not seq.in_decode or seq.params.needs_penalties:
            return 0
        remaining = seq.params.max_tokens - seq.num_output_tokens  # tokens we may still emit
        room = self.max_model_len - seq.num_tokens
        return max(0, min(self.num_spec_tokens, remaining - 1, room - 1))

    # ------------------------------------------------------------------ main entry
    def schedule(self) -> SchedulerOutput:
        out = SchedulerOutput()
        budget = self.max_num_batched_tokens
        now = time.perf_counter()

        # 1) running sequences (decodes and unfinished chunked prefills)
        i = 0
        while i < len(self.running) and budget > 0:
            seq = self.running[i]
            num_new = min(seq.num_tokens - seq.num_computed_tokens, budget)
            num_spec = self._num_spec_for(seq) if num_new == 1 else 0
            num_spec = min(num_spec, budget - num_new)
            slots = seq.num_computed_tokens + num_new + num_spec
            while not self.bm.can_grow(seq, slots):
                victim = self.running[-1]
                self._preempt(victim)
                out.preempted.append(victim)
                if victim is seq:
                    break
            if seq.status != SeqStatus.RUNNING:
                break  # `seq` itself was preempted; everything after it was too
            self.bm.grow(seq, slots)
            out.scheduled.append(ScheduledSeq(seq, num_new, num_spec))
            budget -= num_new + num_spec
            i += 1

        # 2) admit waiting sequences
        if not out.preempted:
            while self.waiting and budget > 0 and len(self.running) < self.max_num_seqs:
                seq = self.waiting[0]
                hits = self.bm.find_cached_prefix(seq)
                num_new = seq.num_tokens - len(hits) * self.bm.block_size
                if num_new > budget:
                    if not self.chunked:
                        break
                    num_new = budget
                if not self.bm.can_admit(seq, hits, num_new):
                    break
                self.waiting.popleft()
                self.bm.admit(seq, hits, num_new)
                seq.status = SeqStatus.RUNNING
                if seq.first_scheduled_time is None:
                    seq.first_scheduled_time = now
                self.running.append(seq)
                out.scheduled.append(ScheduledSeq(seq, num_new, 0))
                budget -= num_new
        return out
