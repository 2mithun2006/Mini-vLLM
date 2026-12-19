"""Incremental detokenization with stop-string handling.

Decoding token-by-token is wrong for byte-level BPE (one character can span several
tokens) and for SentencePiece (leading spaces depend on context), so we re-decode a
small sliding window of tokens and only emit text once it no longer ends in an
incomplete UTF-8 sequence (U+FFFD).
"""

from __future__ import annotations

from minivllm.sequence import Sequence

_CONTEXT = 5  # prompt tokens used as decoding context for the first output tokens


class Detokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def init_seq(self, seq: Sequence) -> None:
        seq.prefix_offset = max(seq.num_prompt_tokens - _CONTEXT, 0)
        seq.read_offset = seq.num_prompt_tokens

    def step(self, seq: Sequence) -> None:
        """Extend `seq.output_text` with the text of newly generated tokens."""
        ids = seq.token_ids
        skip = seq.params.skip_special_tokens
        dec = self.tokenizer.decode
        prefix_text = dec(ids[seq.prefix_offset : seq.read_offset], skip_special_tokens=skip)
        full_text = dec(ids[seq.prefix_offset :], skip_special_tokens=skip)
        if len(full_text) > len(prefix_text) and not full_text.endswith("\ufffd"):
            seq.output_text += full_text[len(prefix_text) :]
            seq.prefix_offset = seq.read_offset
            seq.read_offset = len(ids)

    @staticmethod
    def check_stop_strings(seq: Sequence, num_new_chars: int) -> bool:
        """Truncate at the first stop string; return True if one was found."""
        stops = seq.params.stop
        if not stops:
            return False
        text = seq.output_text
        start = max(0, len(text) - num_new_chars - max(len(s) for s in stops))
        best = -1
        for s in stops:
            j = text.find(s, start)
            if j != -1 and (best == -1 or j < best):
                best = j
        if best != -1:
            seq.output_text = text[:best]
            return True
        return False

    @staticmethod
    def holdback(seq: Sequence) -> int:
        """Characters to withhold while streaming because they might start a stop string."""
        stops = seq.params.stop
        if not stops:
            return 0
        text = seq.output_text
        keep = 0
        for s in stops:
            for n in range(min(len(s) - 1, len(text)), 0, -1):
                if s.startswith(text[-n:]):
                    keep = max(keep, n)
                    break
        return keep
