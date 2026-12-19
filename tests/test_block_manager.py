from minivllm.block_manager import BlockManager
from minivllm.sampling_params import SamplingParams
from minivllm.sequence import Sequence


def seq(tokens, lora=None):
    return Sequence("r", tokens, SamplingParams(lora_id=lora))


def test_allocate_grow_and_free():
    bm = BlockManager(num_blocks=10, block_size=4, enable_prefix_caching=False)
    assert bm.num_free_blocks == 9  # block 0 is reserved
    s = seq(list(range(10)))
    assert bm.can_admit(s, [], 10)
    bm.admit(s, [], 10)
    assert len(s.block_table) == 3 and 0 not in s.block_table
    bm.grow(s, 13)
    assert len(s.block_table) == 4
    bm.free(s)
    assert bm.num_free_blocks == 9 and s.block_table == []


def test_prefix_cache_hit_shares_blocks_and_refcounts():
    bm = BlockManager(num_blocks=16, block_size=4)
    a = seq(list(range(13)))  # 3 full blocks + 1 token
    bm.admit(a, [], 13)
    a.num_computed_tokens = 13
    bm.register_computed(a, 13)
    assert bm.num_cached_blocks() == 3
    b = seq(list(range(12)) + [99, 98])  # shares the first 3 blocks
    hits = bm.find_cached_prefix(b)
    assert hits == a.block_table[:3]
    bm.admit(b, hits, b.num_tokens - 12)
    assert b.num_computed_tokens == 12 and b.num_cached_tokens == 12
    assert all(bm.ref_cnt[x] == 2 for x in hits)
    bm.free(a)
    assert all(bm.ref_cnt[x] == 1 for x in hits)
    bm.free(b)
    # blocks are free but their contents stay cached and can be revived
    assert bm.num_free_blocks == 15 and bm.num_cached_blocks() == 3
    c = seq(list(range(12)) + [5])
    assert bm.find_cached_prefix(c) == hits


def test_never_caches_the_whole_prompt():
    """At least one token must be recomputed so the model produces logits."""
    bm = BlockManager(num_blocks=16, block_size=4)
    a = seq(list(range(8)))
    bm.admit(a, [], 8)
    bm.register_computed(a, 8)
    b = seq(list(range(8)))
    assert len(bm.find_cached_prefix(b)) == 1  # second block is recomputed


def test_partial_and_uncomputed_blocks_are_not_cached():
    bm = BlockManager(num_blocks=16, block_size=4)
    a = seq(list(range(10)))
    bm.admit(a, [], 10)
    bm.register_computed(a, 6)  # only 6 tokens' KV written so far (chunked prefill)
    assert bm.num_cached_blocks() == 1


def test_lru_eviction_prefers_uncached_blocks():
    bm = BlockManager(num_blocks=6, block_size=2, watermark=0.0)
    a = seq([1, 2, 3, 4, 5])
    bm.admit(a, [], 5)  # 3 blocks
    bm.register_computed(a, 4)  # first 2 cached
    cached = a.block_table[:2]
    bm.free(a)
    # 5 usable blocks: 2 cached-free, 3 uncached-free. Allocating 3 must not evict the cache.
    b = seq([9, 9, 9, 9, 9, 9])
    bm.admit(b, [], 6)
    assert not set(cached) & set(b.block_table)
    assert bm.num_cached_blocks() == 2
    # Allocating more now has to evict cached blocks (oldest first).
    c = seq([7, 7, 7])
    bm.admit(c, [], 2)
    assert bm.num_cached_blocks() == 1


def test_lora_id_is_part_of_the_cache_key():
    bm = BlockManager(num_blocks=16, block_size=4)
    a = seq(list(range(9)), lora=None)
    bm.admit(a, [], 9)
    bm.register_computed(a, 9)
    assert bm.find_cached_prefix(seq(list(range(9)), lora=3)) == []
    assert len(bm.find_cached_prefix(seq(list(range(9)), lora=None))) == 2


def test_watermark_blocks_admission():
    bm = BlockManager(num_blocks=101, block_size=1, watermark=0.1)
    s = seq(list(range(95)))
    assert not bm.can_admit(s, [], 95)  # would dip below the 10-block watermark
    assert bm.can_admit(seq(list(range(90))), [], 90)
