"""Paged KV-cache block allocator with automatic prefix caching.

The KV cache is a pool of fixed-size blocks (like pages of RAM). A sequence owns an
ordered list of block ids (its *block table*); token t lives in block
`block_table[t // block_size]` at offset `t % block_size`.

Prefix caching: once a block is full and its KV has been computed, it is published
under a chained hash `h_i = hash(h_{i-1}, tokens of block i, extra_key)`. A new request
whose first blocks hash to published entries reuses those blocks (ref_count += 1) and
skips computing them. Blocks whose ref_count drops to zero go to an LRU free list but
keep their contents, so they can still be revived by a later hit until they are
reallocated. Uncached free blocks are reused before cached ones.

Full blocks are never written again, so sharing needs no copy-on-write.
Block 0 is reserved as the null/padding block and is never handed out.
"""

from __future__ import annotations

from collections import OrderedDict

from minivllm.sequence import Sequence


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int, enable_prefix_caching: bool = True, watermark: float = 0.01):
        if num_blocks < 2:
            raise ValueError("need at least 2 KV blocks (block 0 is reserved)")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self.ref_cnt = [0] * num_blocks
        self.block_hash: list[int | None] = [None] * num_blocks
        self.block_key: list[tuple | None] = [None] * num_blocks  # exact key, guards against hash collisions
        self.hash_to_block: dict[int, int] = {}
        self.free_blocks: OrderedDict[int, None] = OrderedDict((i, None) for i in range(1, num_blocks))
        self.watermark_blocks = max(1, int(watermark * num_blocks))
        # stats
        self.prefix_query_tokens = 0
        self.prefix_hit_tokens = 0

    # ------------------------------------------------------------------ stats
    @property
    def num_usable_blocks(self) -> int:
        return self.num_blocks - 1

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def usage(self) -> float:
        return 1.0 - self.num_free_blocks / self.num_usable_blocks

    def num_cached_blocks(self) -> int:
        return len(self.hash_to_block)

    def prefix_hit_rate(self) -> float:
        return self.prefix_hit_tokens / max(1, self.prefix_query_tokens)

    # ------------------------------------------------------------------ hashing
    @staticmethod
    def _extra_key(seq: Sequence):
        return seq.params.lora_id  # different adapters produce different KV

    def find_cached_prefix(self, seq: Sequence) -> list[int]:
        """Block ids of the longest cached prefix of `seq` (no state is changed)."""
        if not self.enable_prefix_caching:
            return []
        bs = self.block_size
        extra = self._extra_key(seq)
        n = (seq.num_tokens - 1) // bs  # always leave >= 1 token to compute, so we get logits
        parent = None
        hits: list[int] = []
        for i in range(n):
            toks = tuple(seq.token_ids[i * bs : (i + 1) * bs])
            h = hash((parent, toks, extra))
            bid = self.hash_to_block.get(h)
            if bid is None or self.block_key[bid] != (parent, toks, extra):
                break
            hits.append(bid)
            parent = h
        return hits

    # ------------------------------------------------------------------ allocation
    def _allocate(self) -> int:
        bid, _ = self.free_blocks.popitem(last=False)
        h = self.block_hash[bid]
        if h is not None:  # evict its cached contents
            if self.hash_to_block.get(h) == bid:
                del self.hash_to_block[h]
            self.block_hash[bid] = None
            self.block_key[bid] = None
        self.ref_cnt[bid] = 1
        return bid

    def can_admit(self, seq: Sequence, hits: list[int], num_new_tokens: int) -> bool:
        total = _cdiv(len(hits) * self.block_size + num_new_tokens, self.block_size)
        revived = sum(1 for b in hits if self.ref_cnt[b] == 0)
        return (total - len(hits)) + revived <= self.num_free_blocks - self.watermark_blocks

    def admit(self, seq: Sequence, hits: list[int], num_new_tokens: int) -> None:
        """Attach the cached prefix blocks to a new sequence and allocate the rest."""
        assert not seq.block_table
        for b in hits:
            if self.ref_cnt[b] == 0:
                del self.free_blocks[b]
            self.ref_cnt[b] += 1
        seq.block_table = list(hits)
        seq.block_hashes = [self.block_hash[b] for b in hits]
        cached = len(hits) * self.block_size
        seq.num_computed_tokens = cached
        seq.num_draft_computed = cached
        seq.num_cached_tokens = cached
        if self.enable_prefix_caching:
            self.prefix_query_tokens += seq.num_tokens
            self.prefix_hit_tokens += cached
        self.grow(seq, cached + num_new_tokens)

    def can_grow(self, seq: Sequence, num_slots: int) -> bool:
        return _cdiv(num_slots, self.block_size) - len(seq.block_table) <= self.num_free_blocks

    def grow(self, seq: Sequence, num_slots: int) -> None:
        """Make sure the block table covers token positions [0, num_slots)."""
        while len(seq.block_table) * self.block_size < num_slots:
            seq.block_table.append(self._allocate())

    def free(self, seq: Sequence) -> None:
        # Free tail blocks first so they are evicted before the (more shareable) prefix.
        for b in reversed(seq.block_table):
            self.ref_cnt[b] -= 1
            assert self.ref_cnt[b] >= 0
            if self.ref_cnt[b] == 0:
                self.free_blocks[b] = None
                if self.block_hash[b] is None:
                    self.free_blocks.move_to_end(b, last=False)
        seq.block_table = []
        seq.block_hashes = []

    def register_computed(self, seq: Sequence, num_valid_tokens: int) -> None:
        """Publish the full blocks among the first `num_valid_tokens` tokens to the prefix cache."""
        if not self.enable_prefix_caching:
            return
        bs = self.block_size
        extra = self._extra_key(seq)
        n_full = min(num_valid_tokens // bs, len(seq.block_table))
        while len(seq.block_hashes) < n_full:
            i = len(seq.block_hashes)
            parent = seq.block_hashes[-1] if i > 0 else None
            toks = tuple(seq.token_ids[i * bs : (i + 1) * bs])
            h = hash((parent, toks, extra))
            seq.block_hashes.append(h)
            bid = seq.block_table[i]
            if self.block_hash[bid] is None and h not in self.hash_to_block:
                self.block_hash[bid] = h
                self.block_key[bid] = (parent, toks, extra)
                self.hash_to_block[h] = bid

    def reset_prefix_cache(self) -> None:
        for h, b in list(self.hash_to_block.items()):
            if self.ref_cnt[b] == 0:
                self.block_hash[b] = None
                self.block_key[b] = None
                del self.hash_to_block[h]
