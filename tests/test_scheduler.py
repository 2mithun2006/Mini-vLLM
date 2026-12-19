"""Scheduler behaviour, without a model (we fake the forward pass)."""

from minivllm.block_manager import BlockManager
from minivllm.sampling_params import SamplingParams
from minivllm.scheduler import Scheduler
from minivllm.sequence import Sequence, SeqStatus


def make(num_blocks=64, bs=4, budget=16, max_seqs=8, chunked=True, k=0):
    bm = BlockManager(num_blocks, bs, enable_prefix_caching=True, watermark=0.0)
    return Scheduler(bm, max_seqs, budget, max_model_len=1000, enable_chunked_prefill=chunked, num_spec_tokens=k), bm


def fake_run(sched, out, new_token=7):
    """Pretend the model ran: advance computed counters, append a token where a prefill/decode finished."""
    for it in out.scheduled:
        s = it.seq
        s.num_computed_tokens += it.num_new_tokens
        if s.num_computed_tokens == s.num_tokens:
            s.token_ids.append(new_token)
        sched.bm.register_computed(s, s.num_computed_tokens)


def test_decodes_first_then_new_prefills_fill_the_budget():
    sched, _ = make(budget=16)
    a = Sequence("a", list(range(10)), SamplingParams())
    sched.add(a)
    out = sched.schedule()
    assert [(i.seq.request_id, i.num_new_tokens) for i in out.scheduled] == [("a", 10)]
    fake_run(sched, out)
    b = Sequence("b", list(range(100, 130)), SamplingParams())  # 30-token prompt
    sched.add(b)
    out = sched.schedule()
    # a decodes (1 token), b joins mid-flight with a 15-token chunk (budget 16)
    assert [(i.seq.request_id, i.num_new_tokens) for i in out.scheduled] == [("a", 1), ("b", 15)]
    fake_run(sched, out)
    out = sched.schedule()
    assert [(i.seq.request_id, i.num_new_tokens) for i in out.scheduled] == [("a", 1), ("b", 15)]


def test_no_chunking_waits_for_budget():
    sched, _ = make(budget=16, chunked=False)
    sched.add(Sequence("a", list(range(20)), SamplingParams()))
    assert sched.schedule().is_empty  # 20 > 16 and chunking is off


def test_max_num_seqs_caps_the_batch():
    sched, _ = make(budget=100, max_seqs=2)
    for i in range(4):
        sched.add(Sequence(str(i), [1, 2, 3], SamplingParams()))
    out = sched.schedule()
    assert len(out.scheduled) == 2 and len(sched.waiting) == 2


def test_preemption_when_kv_runs_out_and_recompute():
    sched, bm = make(num_blocks=7, bs=2, budget=64)  # 6 usable blocks = 12 token slots
    a = Sequence("a", [1, 2, 3, 4], SamplingParams())
    b = Sequence("b", [5, 6, 7, 8], SamplingParams())
    sched.add(a)
    sched.add(b)
    out = sched.schedule()
    assert len(out.scheduled) == 2
    preempted = False
    for _ in range(6):
        fake_run(sched, out)
        out = sched.schedule()
        if out.preempted:
            preempted = True
            assert out.preempted == [b]  # the newest sequence is the victim
            assert b.status == SeqStatus.WAITING and b.num_computed_tokens == 0 and b.block_table == []
            break
    assert preempted
    assert sched.num_preemptions == 1


def test_speculative_lookahead_reserves_slots():
    sched, bm = make(budget=64, k=3, bs=4)
    a = Sequence("a", [1, 2, 3, 4, 5], SamplingParams(max_tokens=50))
    sched.add(a)
    out = sched.schedule()
    fake_run(sched, out)
    out = sched.schedule()
    it = out.scheduled[0]
    assert (it.num_new_tokens, it.num_spec) == (1, 3)
    assert len(a.block_table) * 4 >= a.num_computed_tokens + 1 + 3


def test_spec_tokens_capped_by_remaining_budget():
    sched, _ = make(budget=64, k=4)
    a = Sequence("a", [1, 2, 3], SamplingParams(max_tokens=3))
    sched.add(a)
    fake_run(sched, sched.schedule())  # 1 output token now; 2 left => at most 1 speculative
    assert sched.schedule().scheduled[0].num_spec == 1


def test_abort_frees_blocks():
    sched, bm = make()
    a = Sequence("a", list(range(10)), SamplingParams())
    sched.add(a)
    sched.schedule()
    free_before = bm.num_free_blocks
    sched.abort("a")
    assert bm.num_free_blocks > free_before and not sched.has_unfinished()
