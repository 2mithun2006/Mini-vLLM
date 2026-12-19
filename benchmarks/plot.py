"""Charts + a markdown summary from results/<tag>/*.json.

    python benchmarks/plot.py --tag cpu     # or gpu

Static PNGs, light mode. Colors follow the system, never its rank:
mini-vLLM = blue (slot 1), HF generate() = orange (slot 2), vLLM = aqua (slot 3).
Lines and bars carry direct value labels because orange/aqua sit below 3:1 contrast on white.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
COLORS = {"minivllm": "#257de0", "hf": "#f47230", "vllm": "#00b894"}
NAMES = {"minivllm": "mini-vLLM", "hf": "HF generate()", "vllm": "vLLM"}
SLOTS = ["#257de0", "#f47230", "#00b894"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "legend.frameon": False,
})


def load(tag: str) -> dict:
    out = {}
    for f in glob.glob(os.path.join(ROOT, "results", tag, "*.json")):
        with open(f) as fh:
            out[os.path.basename(f)[:-5]] = json.load(fh)
    return out


def style(ax, ylabel=None, xlabel=None, logy=False):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=6)
    if logy:
        ax.set_yscale("log")
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def header(fig, title, subtitle):
    import textwrap

    width = int(fig.get_figwidth() * 15)
    fig.text(0.012, 0.975, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.912, textwrap.fill(subtitle, width), fontsize=9, color=INK2, va="top", linespacing=1.4)


def fmt_num(v: float) -> str:
    if v >= 1000:
        return f"{v / 1000:.1f}k"
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def line(ax, xs, ys, key, label_end=True, fmt=fmt_num, label=None):
    c = COLORS.get(key, key)
    ax.plot(xs, ys, color=c, linewidth=2, solid_capstyle="round", solid_joinstyle="round", marker="o", markersize=6.5,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label=label or NAMES.get(key, key), zorder=3)
    if label_end and xs:
        ax.annotate(fmt(ys[-1]), (xs[-1], ys[-1]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9,
                    color=INK, fontweight="bold")


def bars(ax, groups, series, values, colors, fmt=fmt_num, width=0.34, gap=0.02):
    """groups: x labels; series: names; values[s][g]; draws grouped bars with value labels at the tips."""
    n = len(series)
    ymax = max(v for row in values for v in row if v is not None) * 1.18
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    for si, (s, c) in enumerate(zip(series, colors)):
        for gi, v in enumerate(values[si]):
            if v is None:
                continue
            x = gi + (si - (n - 1) / 2) * (width + gap)
            ax.bar(x, v, width=width, color=c, linewidth=0, zorder=3, label=s if gi == 0 else None)
            ax.annotate(fmt(v), (x, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5,
                        color=INK)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)


def save(fig, tag, name):
    d = os.path.join(ROOT, "docs", "img")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{tag}_{name}.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print("[chart]", os.path.relpath(p, ROOT))
    return p


def hw_label(res: dict) -> str:
    dev = next(iter(res.values()))["device"]
    if dev.get("gpu"):
        return f"{dev['gpu']} ({dev.get('gpu_mem_gb', '?')} GB)"
    return f"CPU only, {dev.get('threads')} threads"


# ----------------------------------------------------------------------------- charts
def chart_throughput(res, tag, lines_md):
    systems = [s for s in ("hf", "minivllm", "vllm") if f"offline_{s}" in res]
    if not systems:
        return
    r0 = res[f"offline_{systems[0]}"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    fig.subplots_adjust(top=0.80, left=0.09, right=0.93, bottom=0.13)
    allx = set()
    for s in systems:
        rows = res[f"offline_{s}"]["rows"]
        xs = [r["batch_size"] for r in rows]
        allx |= set(xs)
        line(ax, xs, [r["output_tok_s"] for r in rows], s)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(allx))
    ax.get_xaxis().set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    style(ax, "output tokens / s (higher is better)", "max concurrent sequences")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", ncol=len(systems))
    header(fig, "Offline throughput", f"{r0['model']}, {r0['dtype']}, prompts {r0['input_len'][0]}-{r0['input_len'][1]} tokens, "
           f"outputs {r0['output_len'][0]}-{r0['output_len'][1]} tokens · {hw_label(res)}")
    save(fig, tag, "throughput")
    lines_md.append("### Offline throughput (output tokens/s)\n")
    bs = sorted(allx)
    lines_md.append("| system | " + " | ".join(f"B={b}" for b in bs) + " |")
    lines_md.append("|---|" + "---|" * len(bs))
    for s in systems:
        m = {r["batch_size"]: r["output_tok_s"] for r in res[f"offline_{s}"]["rows"]}
        lines_md.append(f"| {NAMES[s]} | " + " | ".join(f"{m[b]:.0f}" if b in m else "-" for b in bs) + " |")
    for s in systems:
        if res[f"offline_{s}"].get("failed_batch_sizes"):
            lines_md.append(f"\n{NAMES[s]} failed (out of memory) at batch sizes {res[f'offline_{s}']['failed_batch_sizes']}.")
    lines_md.append("")


def _rate_x(rows):
    labels = [f"{float(r['request_rate']):g}" if r["request_rate"] != "inf" else "all at once" for r in rows]
    return list(range(len(rows))), labels


def chart_serving(res, tag, lines_md):
    systems = [s for s in ("hf", "minivllm", "vllm") if f"serving_{s}" in res]
    if not systems:
        return
    r0 = res[f"serving_{systems[0]}"]
    # TTFT p50 / p99 as small multiples sharing one log axis
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.4), sharey=True)
    fig.subplots_adjust(top=0.76, left=0.10, right=0.95, bottom=0.14, wspace=0.14)
    for ax, key, name in zip(axes, ("ttft_p50", "ttft_p99"), ("median", "99th percentile")):
        for s in systems:
            rows = res[f"serving_{s}"]["rows"]
            xs, labels = _rate_x(rows)
            line(ax, xs, [max(r[key], 1e-3) for r in rows], s, fmt=lambda v: f"{v:.2f}s" if v < 10 else f"{v:.0f}s")
        style(ax, "time to first token (log scale)" if key == "ttft_p50" else None, "request rate (req/s)", logy=True)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}s"))
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.3, len(xs) - 0.4)
        ax.set_title(name, loc="left", fontsize=10, color=INK2)
    axes[0].legend(loc="upper left")
    header(fig, "Time to first token under load", f"Poisson arrivals, streaming /v1/completions, prompts {r0['input_len'][0]}-"
           f"{r0['input_len'][1]}, outputs {r0['output_len'][0]}-{r0['output_len'][1]} tokens · {hw_label(res)}")
    save(fig, tag, "ttft")

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    fig.subplots_adjust(top=0.80, left=0.09, right=0.93, bottom=0.14)
    for s in systems:
        rows = res[f"serving_{s}"]["rows"]
        xs, labels = _rate_x(rows)
        line(ax, xs, [r["output_tok_s"] for r in rows], s)
    style(ax, "achieved output tokens / s", "request rate (req/s)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    header(fig, "Serving throughput", "same runs as the TTFT chart; HF serves one generate() call at a time")
    save(fig, tag, "serving_throughput")

    lines_md.append("### Online serving\n")
    lines_md.append("| system | rate (req/s) | output tok/s | TTFT p50 | TTFT p99 | TPOT p50 |")
    lines_md.append("|---|---|---|---|---|---|")
    for s in systems:
        for r in res[f"serving_{s}"]["rows"]:
            lines_md.append(f"| {NAMES[s]} | {r['request_rate']} | {r['output_tok_s']:.0f} | {r['ttft_p50']:.2f}s | "
                            f"{r['ttft_p99']:.2f}s | {r['tpot_p50'] * 1000:.0f} ms |")
    lines_md.append("")


def chart_memory(res, tag, lines_md):
    if "offline_hf" not in res or "offline_minivllm" not in res:
        return
    hf = {r["batch_size"]: r for r in res["offline_hf"]["rows"]}
    mv = {r["batch_size"]: r for r in res["offline_minivllm"]["rows"]}
    bs = sorted(set(hf) & set(mv))
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    fig.subplots_adjust(top=0.80, left=0.09, right=0.97, bottom=0.13)
    vals = [[hf[b]["kv_peak_bytes"] / 2**20 for b in bs], [mv[b]["kv_peak_bytes"] / 2**20 for b in bs]]
    bars(ax, [str(b) for b in bs], ["HF generate() (contiguous, padded)", "mini-vLLM (paged, 16-token blocks)"], vals,
         [COLORS["hf"], COLORS["minivllm"]], fmt=lambda v: f"{v:.0f}")
    style(ax, "peak KV-cache memory, MiB (lower is better)", "max concurrent sequences")
    ax.legend(loc="upper left")
    header(fig, "KV-cache memory at the same workload",
           "HF reserves prompt padding + the batch's longest output for every sequence; paged KV holds only live tokens")
    save(fig, tag, "kv_memory")
    lines_md.append("### Peak KV-cache memory (MiB)\n")
    lines_md.append("| max concurrent seqs | HF generate() | mini-vLLM (paged) | saving |")
    lines_md.append("|---|---|---|---|")
    for b, a, m in zip(bs, *vals):
        lines_md.append(f"| {b} | {a:.0f} | {m:.0f} | {a / max(m, 1e-9):.1f}x |")
    if "gpu_peak_allocated_bytes" in hf[bs[0]]:
        lines_md.append("\n| max concurrent seqs | HF peak GPU memory | mini-vLLM peak GPU memory (incl. pre-allocated pool) |")
        lines_md.append("|---|---|---|")
        for b in bs:
            lines_md.append(f"| {b} | {hf[b]['gpu_peak_allocated_bytes'] / 2**30:.2f} GiB | {mv[b]['gpu_peak_allocated_bytes'] / 2**30:.2f} GiB |")
    lines_md.append("")


def chart_quant(res, tag, lines_md):
    r = res.get("feature_quantization")
    if not r:
        return
    rows = r["rows"]
    labels = [x["label"] for x in rows]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2))
    fig.subplots_adjust(top=0.72, left=0.04, right=0.98, bottom=0.12, wspace=0.25)
    panels = [("weights_bytes", "weight memory, MiB", lambda v: f"{v / 2**20:.0f}", 2**20),
              ("ppl", "wikitext-2 perplexity (lower is better)", lambda v: f"{v:.2f}", 1),
              ("tok_s_b1", "decode tokens/s, batch 1", fmt_num, 1)]
    for ax, (key, title, fmt, scale) in zip(axes, panels):
        vals = [x[key] for x in rows]
        ax.set_ylim(0, max(vals) * 1.2)
        for i, v in enumerate(vals):
            ax.bar(i, v, width=0.55, color=COLORS["minivllm"], linewidth=0, zorder=3)
            ax.annotate(fmt(v), (i, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        style(ax)
        ax.set_yticklabels([])
        ax.set_title(title, loc="left", fontsize=10, color=INK2)
    header(fig, "Weight-only quantization", f"{r['model']}: linear layers INT8 per-channel or INT4 group-wise (round-to-nearest); "
           f"embedding/LM head INT8 · perplexity on {r['eval_tokens']} wikitext-2 tokens · {hw_label(res)}")
    save(fig, tag, "quantization")
    lines_md.append("### Quantization\n")
    lines_md.append("| format | weights | wikitext-2 ppl | decode tok/s (batch 1) | decode tok/s (batch 16) |")
    lines_md.append("|---|---|---|---|---|")
    for x in rows:
        lines_md.append(f"| {x['label']} | {x['weights_bytes'] / 2**20:.0f} MiB | {x['ppl']:.3f} | {x['tok_s_b1']:.1f} | {x['tok_s_b16']:.1f} |")
    lines_md.append("")


def chart_prefix(res, tag, lines_md):
    r = res.get("feature_prefix_caching")
    if not r:
        return
    rows = r["rows"]
    lens = sorted({x["prefix_len"] for x in rows})
    off = [next(x["ttft_after_first"] * 1000 for x in rows if x["prefix_len"] == L and not x["prefix_caching"]) for L in lens]
    on = [next(x["ttft_after_first"] * 1000 for x in rows if x["prefix_len"] == L and x["prefix_caching"]) for L in lens]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    fig.subplots_adjust(top=0.80, left=0.09, right=0.97, bottom=0.13)
    bars(ax, [f"{L} tokens" for L in lens], ["prefix caching off", "prefix caching on"], [off, on], [SLOTS[1], SLOTS[0]],
         fmt=lambda v: f"{v:.0f} ms")
    style(ax, "time to first token, ms", "shared prompt prefix (each request adds 32 unique tokens)")
    ax.legend(loc="upper left")
    header(fig, "Prefix caching", f"{r['model']}: requests that share a system prompt reuse its KV blocks · {hw_label(res)}")
    save(fig, tag, "prefix_caching")
    lines_md.append("### Prefix caching (TTFT)\n")
    lines_md.append("| shared prefix | caching off | caching on | speed-up |")
    lines_md.append("|---|---|---|---|")
    for L, a, b in zip(lens, off, on):
        lines_md.append(f"| {L} | {a:.0f} ms | {b:.0f} ms | {a / b:.1f}x |")
    lines_md.append("")


def chart_spec(res, tag, lines_md):
    r = res.get("feature_spec_decode")
    if not r:
        return
    rows = r["rows"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    fig.subplots_adjust(top=0.80, left=0.09, right=0.97, bottom=0.13)
    vals = [x["tok_s"] for x in rows]
    ax.set_ylim(0, max(vals) * 1.25)
    for i, x in enumerate(rows):
        c = SLOTS[1] if x["k"] == 0 else SLOTS[0]
        ax.bar(i, x["tok_s"], width=0.5, color=c, linewidth=0, zorder=3)
        note = "" if x["acceptance"] is None else f"\n{x['acceptance'] * 100:.0f}% accepted"
        ax.annotate(f"{x['tok_s']:.1f} tok/s{note}", (i, x["tok_s"]), xytext=(0, 3), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([x["label"] for x in rows])
    style(ax, "decode tokens / s (batch size %d)" % r["batch_size"])
    header(fig, "Speculative decoding", f"{r['target']} verifies k tokens drafted by {r['draft']} in one pass; greedy, chat prompts · "
           f"{hw_label(res)}")
    save(fig, tag, "spec_decode")
    lines_md.append("### Speculative decoding\n")
    lines_md.append(f"Target {r['target']}, draft {r['draft']}, batch size {r['batch_size']}.\n")
    lines_md.append("| config | tok/s | acceptance | tokens per target pass |")
    lines_md.append("|---|---|---|---|")
    for x in rows:
        acc = "-" if x["acceptance"] is None else f"{x['acceptance'] * 100:.0f}%"
        lines_md.append(f"| {x['label']} | {x['tok_s']:.1f} | {acc} | {x['tokens_per_target_pass']:.2f} |")
    lines_md.append("")


def chart_lora(res, tag, lines_md):
    r = res.get("feature_lora")
    if not r:
        return
    rows = r["rows"]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    fig.subplots_adjust(top=0.74, left=0.30, right=0.92, bottom=0.08)
    vals = [x["tok_s"] for x in rows][::-1]
    labels = [x["label"] for x in rows][::-1]
    ax.set_xlim(0, max(vals) * 1.15)
    for i, v in enumerate(vals):
        ax.barh(i, v, height=0.55, color=COLORS["minivllm"], linewidth=0, zorder=3)
        ax.annotate(f"{v:.0f} tok/s", (v, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, color=INK)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.set_xticklabels([])
    header(fig, "Multi-LoRA serving", f"{r['model']}: {r['num_adapters']} rank-{r['rank']} adapters on "
           f"{'/'.join(r['targets'])}, one batch mixes adapters; output tokens/s · {hw_label(res)}")
    save(fig, tag, "lora")
    lines_md.append("### Multi-LoRA serving\n")
    lines_md.append(f"{r['num_adapters']} adapters (rank {r['rank']}, {', '.join(r['targets'])}), loaded in "
                    f"{r['adapter_load_s']:.1f}s.\n")
    lines_md.append("| setup | output tok/s |")
    lines_md.append("|---|---|")
    for x in rows:
        lines_md.append(f"| {x['label']} | {x['tok_s']:.0f} |")
    lines_md.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="cpu")
    args = ap.parse_args()
    res = load(args.tag)
    if not res:
        print("no results for", args.tag)
        return
    md = [f"## Results ({hw_label(res)})\n"]
    for fn in (chart_throughput, chart_serving, chart_memory, chart_prefix, chart_spec, chart_quant, chart_lora):
        try:
            fn(res, args.tag, md)
        except Exception as e:  # keep going so one broken result file doesn't hide the rest
            print(f"[warn] {fn.__name__}: {e}")
    p = os.path.join(ROOT, "results", args.tag, "summary.md")
    with open(p, "w") as f:
        f.write("\n".join(md))
    print("[summary]", os.path.relpath(p, ROOT))


if __name__ == "__main__":
    main()
