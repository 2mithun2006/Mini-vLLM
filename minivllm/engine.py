"""The engine loop: schedule -> run the model -> sample -> update sequences.

`LLMEngine.step()` performs one iteration of continuous batching. `LLM` wraps it in
an offline `generate()` API; `minivllm.entrypoints.async_engine` drives it for the
streaming server.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import replace

import torch

from minivllm.block_manager import BlockManager
from minivllm.config import EngineConfig, ModelConfig
from minivllm.detokenizer import Detokenizer
from minivllm.model_runner import ModelRunner, Segment
from minivllm.sampler import Sampler, process_logits
from minivllm.sampling_params import SamplingParams
from minivllm.scheduler import Scheduler, SchedulerOutput
from minivllm.sequence import CompletionOutput, RequestOutput, Sequence

log = logging.getLogger("minivllm")


class LLMEngine:
    def __init__(self, cfg: EngineConfig):
        from transformers import AutoTokenizer

        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.device = cfg.resolved_device()
        self.dtype = cfg.resolved_dtype()
        self.model_cfg = ModelConfig.from_pretrained(cfg.model)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer or self.model_cfg.path)
        max_len = cfg.max_model_len or min(self.model_cfg.max_position_embeddings, 4096)
        if not cfg.enable_chunked_prefill:
            max_len = min(max_len, cfg.max_num_batched_tokens)
        self.runner = ModelRunner(self.model_cfg, cfg, self.device, self.dtype, max_len)

        self.draft_runner: ModelRunner | None = None
        if cfg.speculative_model:
            dmc = ModelConfig.from_pretrained(cfg.speculative_model)
            if dmc.vocab_size != self.model_cfg.vocab_size:
                raise ValueError("draft and target models must share the vocabulary")
            self.draft_runner = ModelRunner(dmc, replace(cfg, quantization=None), self.device, self.dtype, max_len)

        if cfg.enable_lora:
            from minivllm.layers.lora import LoRAManager

            if cfg.speculative_model:
                raise ValueError("speculative decoding together with LoRA adapters is not supported")

            self.runner.lora_manager = LoRAManager(self.runner.model, cfg.max_loras, cfg.max_lora_rank, self.device, self.dtype,
                                                   cfg.lora_target_modules)

        num_blocks = self._num_kv_blocks()
        self.runner.allocate_kv_cache(num_blocks)
        if self.draft_runner:
            self.draft_runner.allocate_kv_cache(num_blocks)  # same block ids index both caches
        self.block_manager = BlockManager(num_blocks, cfg.block_size, cfg.enable_prefix_caching)
        fit = (num_blocks - 1 - self.block_manager.watermark_blocks) * cfg.block_size
        self.max_model_len = min(max_len, fit)
        self.runner.max_model_len = self.max_model_len
        if self.draft_runner:
            self.draft_runner.max_model_len = self.max_model_len
        self.scheduler = Scheduler(
            self.block_manager,
            cfg.max_num_seqs,
            cfg.max_num_batched_tokens,
            self.max_model_len,
            cfg.enable_chunked_prefill,
            cfg.num_speculative_tokens if self.draft_runner else 0,
        )
        self.sampler = Sampler(cfg.seed)
        self.detok = Detokenizer(self.tokenizer)
        self.eos_ids = set(self.model_cfg.eos_token_ids)
        if self.tokenizer.eos_token_id is not None:
            self.eos_ids.add(self.tokenizer.eos_token_id)
        self.seqs: dict[str, Sequence] = {}
        self.stats = {"steps": 0, "prompt_tokens": 0, "generated_tokens": 0, "spec_proposed": 0, "spec_accepted": 0}

        if self.device.type == "cuda" and cfg.use_cuda_graph:  # graphs serve base-model decode batches
            try:
                self.runner.capture_cuda_graphs()
                if self.draft_runner:
                    self.draft_runner.capture_cuda_graphs()
            except Exception as e:  # never fail serving because of graphs
                log.warning("CUDA graph capture failed (%s); running eagerly", e)
                self.runner.graphs.clear()
                if self.draft_runner:
                    self.draft_runner.graphs.clear()
        log.info(
            "engine ready: %s on %s/%s, %d KV blocks x %d tokens, max_model_len=%d",
            self.model_cfg.arch, self.device, self.dtype, num_blocks, cfg.block_size, self.max_model_len,
        )

    # ------------------------------------------------------------------ memory planning
    def _num_kv_blocks(self) -> int:
        cfg = self.cfg
        if cfg.num_kv_blocks:
            return cfg.num_kv_blocks
        per_block = self.runner.kv_bytes_per_block()
        if self.draft_runner:
            per_block += self.draft_runner.kv_bytes_per_block()
        if self.device.type == "cuda":
            peak = self.runner.profile_peak_activation_bytes(cfg.max_num_batched_tokens)
            if self.draft_runner:
                peak = max(peak, self.draft_runner.profile_peak_activation_bytes(cfg.max_num_batched_tokens))
            free, total = torch.cuda.mem_get_info()
            in_use = total - free
            reserve = 512 * 2**20  # CUDA graphs, sampler temporaries, fragmentation
            budget = total * cfg.gpu_memory_utilization - in_use - peak - reserve
            n = int(budget // per_block)
            if n < 16:
                raise RuntimeError(f"not enough GPU memory for the KV cache (budget {budget / 2**30:.2f} GiB)")
            return n
        return max(16, int(cfg.kv_cache_memory_gb * 2**30 // per_block))

    def memory_report(self) -> dict:
        r = {
            "weights_bytes": self.runner.weight_bytes(),
            "kv_cache_bytes": self.runner.num_blocks * self.runner.kv_bytes_per_block(),
            "kv_blocks": self.runner.num_blocks,
            "kv_usage": self.block_manager.usage(),
        }
        if self.runner.lora_manager is not None:
            r["lora_bytes"] = self.runner.lora_manager.nbytes()
        if self.draft_runner:
            r["draft_weights_bytes"] = self.draft_runner.weight_bytes()
            r["draft_kv_cache_bytes"] = self.draft_runner.num_blocks * self.draft_runner.kv_bytes_per_block()
        return r

    # ------------------------------------------------------------------ requests
    def add_request(
        self,
        prompt: str | list[int],
        params: SamplingParams | None = None,
        request_id: str | None = None,
    ) -> str:
        params = params or SamplingParams()
        request_id = request_id or uuid.uuid4().hex
        if isinstance(prompt, str):
            ids = self.tokenizer.encode(prompt)
            text = prompt
        else:
            ids, text = list(prompt), None
        if not ids:
            raise ValueError("empty prompt")
        if len(ids) >= self.max_model_len:
            raise ValueError(f"prompt has {len(ids)} tokens; max_model_len is {self.max_model_len}")
        if params.max_tokens > self.max_model_len - len(ids):
            params = replace(params, max_tokens=self.max_model_len - len(ids))
        if params.lora_id is not None and self.runner.lora_manager is None:
            raise ValueError("this engine was started without LoRA support")
        seq = Sequence(request_id, ids, params, text)
        self.detok.init_seq(seq)
        self.seqs[request_id] = seq
        self.scheduler.add(seq)
        return request_id

    def abort_request(self, request_id: str) -> None:
        seq = self.scheduler.abort(request_id)
        if seq is not None:
            self.sampler.release(seq.seq_id)
        self.seqs.pop(request_id, None)

    def load_lora(self, name: str, path: str) -> int:
        """Load a PEFT LoRA adapter; returns the id to pass as SamplingParams(lora_id=...)."""
        if self.runner.lora_manager is None:
            raise ValueError("start the engine with enable_lora=True")
        return self.runner.lora_manager.load_adapter(name, path)

    def has_unfinished_requests(self) -> bool:
        return self.scheduler.has_unfinished()

    # ------------------------------------------------------------------ one iteration
    def step(self) -> list[RequestOutput]:
        sched = self.scheduler.schedule()
        if sched.is_empty:
            return []
        self.stats["steps"] += 1
        if self.draft_runner is not None:
            new_tokens, logprobs = self._spec_step(sched)
        else:
            new_tokens, logprobs = self._normal_step(sched)
        return self._postprocess(sched, new_tokens, logprobs)

    def _normal_step(self, sched: SchedulerOutput):
        segs, sample_seqs = [], []
        for it in sched.scheduled:
            seq = it.seq
            start = seq.num_computed_tokens
            completes = start + it.num_new_tokens == seq.num_tokens
            segs.append(
                Segment(seq.token_ids[start : start + it.num_new_tokens], start, seq.block_table, int(completes), seq.params.lora_id)
            )
            if completes:
                sample_seqs.append(seq)
        logits = self.runner.execute(segs)
        for it in sched.scheduled:
            it.seq.num_computed_tokens += it.num_new_tokens
        new_tokens: dict[int, list[int]] = {}
        lps: dict[int, list] = {}
        if sample_seqs:
            toks, lp = self.sampler(
                logits, [s.params for s in sample_seqs], [s.seq_id for s in sample_seqs], [s.token_ids for s in sample_seqs]
            )
            toks = toks.tolist()
            for i, (s, t) in enumerate(zip(sample_seqs, toks)):
                new_tokens[s.seq_id] = [t]
                if lp is not None and s.params.logprobs is not None:
                    lps[s.seq_id] = [self._logprob_entry(lp[i], t, s.params.logprobs)]
        return new_tokens, lps

    def _logprob_entry(self, row: torch.Tensor, tok: int, k: int) -> dict:
        entry = {"token_id": tok, "logprob": float(row[tok])}
        if k > 0:
            v, i = torch.topk(row, k)
            entry["top"] = list(zip(i.tolist(), v.tolist()))
        return entry

    # ------------------------------------------------------------------ speculative decoding
    def _spec_step(self, sched: SchedulerOutput):
        """Draft k tokens with the small model, verify all of them with one target pass.

        Target KV covers [0, num_computed); draft KV covers [0, num_draft_computed). Each step
        first lets the draft catch up on every token the target will have seen, then proposes.
        """
        from minivllm.spec_decode import propose_and_verify

        return propose_and_verify(self, sched)

    # ------------------------------------------------------------------ bookkeeping
    def _stop_reason(self, seq: Sequence, tok: int) -> str | None:
        p = seq.params
        if seq.num_output_tokens >= p.min_tokens:
            if tok in p.stop_token_ids:
                return "stop"
            if not p.ignore_eos and tok in self.eos_ids:
                return "stop"
        if seq.num_output_tokens >= p.max_tokens or seq.num_tokens >= self.max_model_len:
            return "length"
        return None

    def _postprocess(self, sched: SchedulerOutput, new_tokens: dict, logprobs: dict) -> list[RequestOutput]:
        outputs = []
        now = time.perf_counter()
        spec = self.draft_runner is not None
        for it in sched.scheduled:
            seq = it.seq
            valid = min(seq.num_computed_tokens, seq.num_draft_computed) if spec else seq.num_computed_tokens
            self.block_manager.register_computed(seq, valid)
            toks = new_tokens.get(seq.seq_id)
            if not toks:
                continue  # chunked prefill still in progress
            if seq.first_token_time is None:
                seq.first_token_time = now
                self.stats["prompt_tokens"] += seq.num_prompt_tokens
            reason = None
            appended = []
            for t in toks:
                seq.token_ids.append(t)
                appended.append(t)
                reason = self._stop_reason(seq, t)
                if reason:
                    break
            self.stats["generated_tokens"] += len(appended)
            if seq.seq_id in logprobs:
                seq.output_logprobs.extend(logprobs[seq.seq_id][: len(appended)])
            before = len(seq.output_text)
            self.detok.step(seq)
            if self.detok.check_stop_strings(seq, len(seq.output_text) - before):
                reason = "stop"
            if reason:
                self.scheduler.finish(seq, reason)
                self.sampler.release(seq.seq_id)
                self.seqs.pop(seq.request_id, None)
            outputs.append(self._make_output(seq, appended))
        return outputs

    def _make_output(self, seq: Sequence, new_ids: list[int]) -> RequestOutput:
        finished = seq.is_finished
        end = len(seq.output_text) if finished else len(seq.output_text) - self.detok.holdback(seq)
        end = max(end, seq.sent_text_len)
        delta = seq.output_text[seq.sent_text_len : end]
        seq.sent_text_len = end
        comp = CompletionOutput(
            index=0,
            text=seq.output_text if finished else seq.output_text[:end],
            token_ids=seq.output_token_ids,
            finish_reason=seq.finish_reason,
            delta_text=delta,
            delta_token_ids=new_ids,
            logprobs=seq.output_logprobs if seq.params.logprobs is not None else None,
        )
        metrics = {
            "arrival_time": seq.arrival_time,
            "first_scheduled_time": seq.first_scheduled_time,
            "first_token_time": seq.first_token_time,
            "finish_time": seq.finish_time,
            "num_prompt_tokens": seq.num_prompt_tokens,
            "num_cached_tokens": seq.num_cached_tokens,
            "num_output_tokens": seq.num_output_tokens,
            "num_preemptions": seq.num_preemptions,
            "spec_proposed": seq.num_spec_proposed,
            "spec_accepted": seq.num_spec_accepted,
        }
        return RequestOutput(seq.request_id, seq.prompt, seq.prompt_token_ids, [comp], finished, metrics)


class LLM:
    """Offline batch inference: `LLM("Qwen/Qwen2.5-0.5B-Instruct").generate(prompts, params)`."""

    def __init__(self, model: str, **kwargs):
        self.engine = LLMEngine(EngineConfig(model=model, **kwargs))
        self.tokenizer = self.engine.tokenizer

    def generate(
        self,
        prompts: list[str] | list[list[int]] | str,
        params: SamplingParams | list[SamplingParams] | None = None,
        use_tqdm: bool = False,
    ) -> list[RequestOutput]:
        if isinstance(prompts, str) or (prompts and isinstance(prompts[0], int)):
            prompts = [prompts]  # type: ignore[list-item]
        params_list = params if isinstance(params, list) else [params or SamplingParams()] * len(prompts)
        ids = [self.engine.add_request(p, sp) for p, sp in zip(prompts, params_list)]
        final: dict[str, RequestOutput] = {}
        bar = None
        if use_tqdm:
            from tqdm import tqdm

            bar = tqdm(total=len(ids), desc="generate")
        while self.engine.has_unfinished_requests():
            for out in self.engine.step():
                if out.finished:
                    final[out.request_id] = out
                    if bar:
                        bar.update(1)
        if bar:
            bar.close()
        return [final[i] for i in ids]

    def chat(self, conversations, params=None, **kw) -> list[RequestOutput]:
        if conversations and isinstance(conversations[0], dict):
            conversations = [conversations]
        prompts = [
            self.tokenizer.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in conversations
        ]
        ids = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        return self.generate(ids, params, **kw)
