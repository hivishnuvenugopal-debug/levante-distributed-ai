"""Estimate GPU memory and communication of a Megatron training config, to pick configs worth running.

For a model (dense GPT or MoE) and a parallel layout (TP, PP, EP, DP, micro-batch, recompute) it
estimates, per GPU:
  - memory: weights + gradients + optimizer state + activations (+ logits)  -> does it fit in 80 GB?
  - bytes sent per training step by each parallel group (TP, PP, EP, DP), and whether that group
    talks over NVLink (inside a node) or InfiniBand (between nodes)
  - a rough step time: compute at our measured speed + communication at our measured bandwidths
It then prints a shortlist for the Day 6 dense sweep and the Day 8 MoE sweep.

These are estimates for ranking configs, not predictions: the 1-node check at the top of the output
shows how far off they are for the runs we have measured.

    python3 scripts/estimate.py           # calibration + both shortlists
    python3 scripts/estimate.py --all     # every config that fits, not only the shortlist
    python3 scripts/estimate.py --overlap # Day 11: step time with the DP sync overlapped

Plain Python 3.6 (runs on the login node without any module).
Formulas: Korthikanti et al. 2022 "Reducing Activation Recomputation in Large Transformer Models"
(activations), Megatron-LM docs (distributed optimizer bytes per parameter), Narayanan et al. 2021
(FLOPs per token, pipeline bubble).
"""
import sys

# ---------------------------------------------------------------------------------------------
# Hardware and measured numbers (Levante A100 nodes, see notes.md)
# ---------------------------------------------------------------------------------------------
GPUS_PER_NODE = 4
USABLE_GB = 72            # of 80 GB: leave ~8 GB for CUDA context, NCCL buffers, fragmentation
ACHIEVED_TFLOPS = 187     # TFLOP/s per GPU we reached: 1.3B GPT, TP=1, 1 node (job 29452172)

# Bus bandwidth in GB/s from our nccl-tests at ~32 MB messages (results/nccl_tests.csv), about the
# size of one TP/EP message here. A group that crosses nodes is limited by InfiniBand.
BUSBW = {
    "nvlink": {"gather": 140, "alltoall": 145},   # 1 node (job 29443191): all_gather/reduce_scatter, alltoall
    "ib":     {"gather": 40,  "alltoall": 12},    # 2-16 nodes: ~40 GB/s rings; alltoall 17 -> 10 GB/s
}

BYTES_BF16 = 2

# Vocabulary of the real training data from Day 5 on: GPT-2's tokenizer (scripts/get_data.sh).
# The Day 4 check below keeps 32000, the vocabulary of its random-token (mock) data.
GPT2_VOCAB = 50257


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------
def gpt(name, layers, hidden, heads, seq=2048, vocab=32000, experts=0, topk=0):
    """A GPT model as a plain dict. experts=0 means dense; the MLP is 4 x hidden wide (GPT-style)."""
    return {"name": name, "layers": layers, "hidden": hidden, "heads": heads, "seq": seq,
            "vocab": vocab, "ffn": 4 * hidden, "experts": experts, "topk": topk}


# ---------------------------------------------------------------------------------------------
# Parameters per GPU
# ---------------------------------------------------------------------------------------------
def params_per_gpu(m, tp, pp, ep):
    """Parameters held by one GPU of the first pipeline stage (it also holds the embedding,
    so it is the fullest stage). Returns (dense params, expert params).

    Counted exactly like Megatron (checked: 1.3B model gives 1,278,332,928 at TP=1 and
    323,084,288 at TP=4, the numbers in the job 29452172 logs)."""
    h, f = m["hidden"], m["ffn"]
    # Attention: QKV (3h x h) and output projection (h x h) are split over TP; the QKV bias is
    # split, the output bias is not (row-parallel layers keep the full bias).
    attention = (4 * h * h + 3 * h) // tp + h
    layer_norms = 2 * 2 * h                              # 2 layer norms, weight + bias, not split
    if m["experts"] == 0:
        # MLP: h -> f -> h, split over TP; first bias split, second not.
        mlp = (2 * h * f + f) // tp + h
        experts = 0
    else:
        # Router (h x experts) is small and copied on every GPU. Each GPU holds experts/ep experts,
        # each split over TP (Megatron's expert-TP defaults to TP).
        mlp = h * m["experts"]
        experts = (m["experts"] // ep) * ((2 * h * f + f) // tp + h)
    layers_here = m["layers"] // pp
    # Megatron pads the vocabulary to a multiple of 128 x TP so it splits evenly.
    padded_vocab = -(-m["vocab"] // (128 * tp)) * (128 * tp)
    embedding = padded_vocab * h // tp + m["seq"] * h     # word (split) + position embedding
    final_norm = 2 * h
    dense = layers_here * (attention + layer_norms + mlp) + embedding + final_norm
    return dense, layers_here * experts


# ---------------------------------------------------------------------------------------------
# Memory per GPU
# ---------------------------------------------------------------------------------------------
def memory_gb(m, c):
    """Memory (GB) of one first-stage GPU: (static, activations, total)."""
    dense, expert = params_per_gpu(m, c["tp"], c["pp"], c["ep"])

    # Static memory with bf16 training + Megatron's distributed optimizer:
    #   bf16 weights (2 B) + fp32 gradients (4 B) on every GPU, and
    #   fp32 master weights + Adam m + Adam v (4+4+4 = 12 B), shared out over the data-parallel group.
    # Expert weights are shared out over the expert data-parallel group (smaller: DP / EP).
    static = dense * (6 + 12 / c["dp"]) + expert * (6 + 12 / (c["dp"] // c["ep"]))

    # Activations kept for the backward pass, per layer and micro-batch (Korthikanti et al.):
    #   attention block 11*s*b*h, MLP 3*s*b*h + 4*s*b*f (19*s*b*h for f = 4h), layer norms 4*s*b*h.
    # The attention-score term 5*a*s*s*b is left out: fused/flash attention does not store scores.
    # With TP + sequence parallel, everything is split over the TP GPUs.
    s, b, h, f = m["seq"], c["mbs"], m["hidden"], m["ffn"]
    if m["experts"] == 0:
        mlp_act = 3 * s * b * h + 4 * s * b * f
    else:
        # Each token visits topk experts: their MLP activations plus the permuted token copies.
        mlp_act = 3 * s * b * h + m["topk"] * (4 * s * b * f + 2 * s * b * h)
    per_layer = (11 * s * b * h + mlp_act + 4 * s * b * h) / c["tp"]
    if c["recompute"] == "full":
        # Full recompute keeps only each layer's input (2 bytes x s*b*h) and recomputes the rest
        # in the backward pass; one layer's full activations exist at a time.
        stored = 2 * s * b * h / c["tp"] * (m["layers"] // c["pp"]) + per_layer
    else:
        stored = per_layer * (m["layers"] // c["pp"])
    # Pipeline schedule 1F1B: the first stage holds activations of up to PP micro-batches at once.
    in_flight = min(c["pp"], c["micro_batches"])
    activations = stored * in_flight
    # Output logits in fp32 (4 B) for the loss, split over TP (on the last stage; counted here as
    # if on the same GPU, which is true for PP = 1 and slightly pessimistic for PP > 1).
    logits = s * b * m["vocab"] * 4 / c["tp"]
    gb = 1e9
    return static / gb, (activations + logits) / gb, (static + activations + logits) / gb


# ---------------------------------------------------------------------------------------------
# Communication per GPU and step
# ---------------------------------------------------------------------------------------------
def group_link(span):
    """Megatron orders ranks tp-cp-ep-dp-pp: a group whose ranks span `span` consecutive ranks
    stays inside one node (NVLink) if span <= 4, else it crosses nodes (InfiniBand)."""
    return "nvlink" if span <= GPUS_PER_NODE else "ib"


def communication(m, c):
    """Bytes each GPU sends per training step, per group, and the time at our measured bandwidth.
    Returns {group: (gigabytes, link, seconds)}."""
    s, b, h = m["seq"], c["mbs"], m["hidden"]
    tp, pp, ep, dp = c["tp"], c["pp"], c["ep"], c["dp"]
    layers_here = m["layers"] // pp
    n = c["micro_batches"]
    act_msg = s * b * h * BYTES_BF16              # one layer's activations for one micro-batch
    out = {}

    # TP with sequence parallel: per layer, forward 2 all-gathers + 2 reduce-scatters, backward
    # the same (+ one more forward with full recompute). In a ring each GPU sends (tp-1)/tp of it.
    if tp > 1:
        count = 8 + (4 if c["recompute"] == "full" else 0)
        gbytes = layers_here * n * count * (tp - 1) / tp * act_msg / 1e9
        link = group_link(tp)
        out["TP"] = (gbytes, link, gbytes / BUSBW[link]["gather"])

    # PP: each micro-batch sends its activations forward and gradients back across each stage
    # boundary; with sequence parallel only 1/tp of it per GPU.
    if pp > 1:
        gbytes = 2 * n * act_msg / tp / 1e9
        link = group_link(tp * dp * pp)           # pp is the outermost dimension
        out["PP"] = (gbytes, link, gbytes / BUSBW[link]["gather"])

    # EP (MoE): per MoE layer, an all-to-all to send tokens to their experts and one to bring
    # them back, in forward and backward (4 in total). Each token goes to topk experts.
    if m["experts"] and ep > 1:
        tokens_msg = (s / tp) * b * m["topk"] * h * BYTES_BF16
        gbytes = layers_here * n * 4 * (ep - 1) / ep * tokens_msg / 1e9
        link = group_link(tp * ep)
        out["EP"] = (gbytes, link, gbytes / BUSBW[link]["alltoall"])

    # DP with the distributed optimizer, once per step: reduce-scatter the fp32 gradients (4 B)
    # and all-gather the updated bf16 weights (2 B). Experts use the smaller expert-DP group.
    dense, expert = params_per_gpu(m, tp, pp, ep)
    link = group_link(tp * dp)
    gbytes, seconds = 0.0, 0.0
    if dp > 1:
        part = (dp - 1) / dp * dense * 6 / 1e9
        gbytes += part
        seconds += dp_seconds(part, link, tp)
    if expert and dp // ep > 1:
        part = (dp // ep - 1) / (dp // ep) * expert * 6 / 1e9
        gbytes += part
        seconds += dp_seconds(part, link, tp * ep)
    if gbytes:
        out["DP"] = (gbytes, link, seconds)
    return out


def dp_seconds(gbytes, link, stride):
    """Time of one DP sync of `gbytes` per GPU, for DP groups whose ranks are `stride` apart.

    A ring over nodes sends each GPU's share through the node's InfiniBand ports once, so the
    nccl-tests bus bandwidth (~40 GB/s) is really the node's bandwidth. With stride > 1 the GPUs
    of one node belong to different DP groups (TP2: 2 groups, TP4 or EP4: 4), whose rings all run at
    the same time through the same 2 ports: each gets 1/stride of the bandwidth.
    Measured, DP sync on 4 nodes (Day 6, dense 2.7B): TP1 0.36 s, TP2 0.33 s, TP4 0.31 s, nearly the
    same, as this predicts (the bytes per GPU fall by TP, the rings sharing a node grow by TP).
    Day 8 MoE: the expert weights (stride TP x EP = 4) took 1.1 s, 4x what a full ring would take.
    Inside one node (NVLink) every GPU has its own links, so no sharing."""
    rings_per_node = min(stride, GPUS_PER_NODE) if link == "ib" else 1
    return gbytes * rings_per_node / BUSBW[link]["gather"]


# ---------------------------------------------------------------------------------------------
# Compute time and the full estimate
# ---------------------------------------------------------------------------------------------
def flops_per_token(m, recompute):
    """Training FLOPs per token (forward + backward = 3 x forward = 6 x matmul params), counted the
    way Megatron does (causal attention counts half). Full recompute adds one more forward."""
    h, L, s = m["hidden"], m["layers"], m["seq"]
    mlp = 2 * h * m["ffn"]
    if m["experts"]:
        mlp = m["topk"] * mlp + h * m["experts"]          # only topk experts run per token
    layer_matmuls = L * (4 * h * h + mlp)
    attention = L * s * h                                 # QK^T and scores x V, causal half
    factor = 8 if recompute == "full" else 6
    return factor * (layer_matmuls + attention) + 6 * m["vocab"] * h


def estimate(m, nodes, tp, pp, ep, mbs, recompute, global_batch):
    """Full estimate for one config, or None if the layout is not possible."""
    gpus = nodes * GPUS_PER_NODE
    if gpus % (tp * pp) or m["layers"] % pp or m["heads"] % tp:
        return None
    dp = gpus // (tp * pp)
    if m["experts"] and (dp % ep or m["experts"] % ep):
        return None
    if global_batch % (dp * mbs):
        return None
    c = {"tp": tp, "pp": pp, "ep": ep, "dp": dp, "mbs": mbs, "recompute": recompute,
         "micro_batches": global_batch // (dp * mbs)}

    static, act, total = memory_gb(m, c)
    comm = communication(m, c)
    tokens = global_batch * m["seq"]
    compute = tokens * flops_per_token(m, recompute) / gpus / (ACHIEVED_TFLOPS * 1e12)
    bubble = (pp - 1) / c["micro_batches"]                # 1F1B pipeline: idle share at start/end
    # No overlap assumed: real runs hide part of DP (and some TP/EP) behind compute, so this is
    # an upper bound that is fair for ranking.
    step = compute * (1 + bubble) + sum(t for _, _, t in comm.values())
    c.update({"static_gb": static, "act_gb": act, "mem_gb": total, "fits": total <= USABLE_GB,
              "compute_s": compute, "bubble": bubble, "comm": comm, "step_s": step,
              "tok_s_gpu": tokens / step / gpus})
    return c


def overlapped(c):
    """Step time if the DP sync overlaps compute (Megatron --overlap-grad-reduce and
    --overlap-param-gather, Day 11). Returns (hidden seconds, step seconds).

    The gradient reduce-scatter can only start once the LAST micro-batch's backward pass has
    produced a bucket's gradients (earlier micro-batches only add into the same gradients), and
    the weight all-gather has to finish before the FIRST micro-batch's forward pass needs each
    layer. So the window is one micro-batch's backward (2/3 of its compute) plus one micro-batch's
    forward (1/3): compute / micro-batches. At most that much of the DP sync can hide; fewer
    micro-batches per step (more GPUs at the same global batch) means a larger window.
    Not modelled: NCCL kernels take GPU cores while they run, so overlapped compute gets slower."""
    if "DP" not in c["comm"]:
        return 0.0, c["step_s"]
    window = c["compute_s"] / c["micro_batches"]
    hidden = min(c["comm"]["DP"][2], window)
    return hidden, c["step_s"] - hidden


def print_overlap():
    """Day 11: estimated step time without and with overlap, GBS 256, at 4 and 8 nodes."""
    m27 = gpt("GPT 2.7B", layers=32, hidden=2560, heads=32, vocab=GPT2_VOCAB)
    moe = gpt("MoE 8x (1.3B base), top-2", layers=24, hidden=2048, heads=16, experts=8, topk=2,
              vocab=GPT2_VOCAB)
    print("## Day 11: overlapping the DP sync (global batch 256, TP1 PP1, MBS 4)\n")
    print("| Model | Nodes | micro-batches | compute s | DP sync s | window s | hidden s "
          "| step s now | step s overlap | gain |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m, ep in ((m27, 1), (moe, 4)):
        for nodes in (4, 8):
            c = estimate(m, nodes, 1, 1, ep, 4, "none", 256)
            hidden, step = overlapped(c)
            print("| %s | %d | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.0f%% |" % (
                m["name"].split(",")[0], nodes, c["micro_batches"], c["compute_s"], c["comm"]["DP"][2],
                c["compute_s"] / c["micro_batches"], hidden, c["step_s"], step,
                100 * (c["step_s"] / step - 1)))
    print()


# ---------------------------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------------------------
def comm_cell(c, group):
    if group not in c["comm"]:
        return "-"
    gbytes, link, seconds = c["comm"][group]
    return "%.1f GB %s %.2fs" % (gbytes, "NV" if link == "nvlink" else "IB", seconds)


def print_table(rows, moe=False):
    head = "| TP | PP |" + (" EP |" if moe else "") + " DP | mbs | recompute | mem GB (static+act) |" \
           " compute s | bubble | TP comm | PP comm |" + (" EP comm |" if moe else "") + \
           " DP comm | step s | tok/s/GPU |"
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    for c in rows:
        cells = [c["tp"], c["pp"]] + ([c["ep"]] if moe else []) + [
            c["dp"], c["mbs"], c["recompute"],
            "%.0f (%.0f+%.0f)" % (c["mem_gb"], c["static_gb"], c["act_gb"]),
            "%.2f" % c["compute_s"], "%.0f%%" % (100 * c["bubble"]),
            comm_cell(c, "TP"), comm_cell(c, "PP")] + ([comm_cell(c, "EP")] if moe else []) + [
            comm_cell(c, "DP"), "%.2f" % c["step_s"], "%.0f" % c["tok_s_gpu"]]
        print("| " + " | ".join(str(x) for x in cells) + " |")
    print()


def sweep(m, nodes, global_batch, tps, pps, eps, mbss, recomputes):
    rows = []
    for tp in tps:
        for pp in pps:
            for ep in eps:
                for mbs in mbss:
                    for rc in recomputes:
                        c = estimate(m, nodes, tp, pp, ep, mbs, rc, global_batch)
                        if c and c["fits"]:
                            rows.append(c)
    rows.sort(key=lambda c: -c["tok_s_gpu"])
    return rows


def preference(c):
    """Within one parallel shape, which config to run. The estimate cannot rank these itself: it
    does not model that bigger micro-batches give bigger, faster matrix multiplications (our
    measured 187 TFLOP/s is at micro-batch 4). So: no recompute if it fits, then the largest
    micro-batch that fits."""
    return (c["recompute"] != "none", -c["mbs"])


def shortlist(rows, shape_keys, count):
    """One config per parallel shape (e.g. each TP x PP), chosen by preference(); shapes are then
    ordered by estimated speed, fastest first."""
    best = {}
    for c in rows:
        shape = tuple(c[k] for k in shape_keys)
        if shape not in best or preference(c) < preference(best[shape]):
            best[shape] = c
    picked = sorted(best.values(), key=lambda c: -c["tok_s_gpu"])
    return picked[:count]


def main():
    show_all = "--all" in sys.argv
    if "--overlap" in sys.argv:
        print_overlap()
        return

    # --- 1. Check against what we measured (job 29452172: 1 node, global batch 64, mbs 4)
    m13 = gpt("GPT 1.3B", layers=24, hidden=2048, heads=16, vocab=32000)
    # Measured: step time in s, and peak memory ("max allocated" over the whole run) in GiB.
    # Megatron reports memory in MiB (it prints "MB"), so its numbers are binary: 1 GiB = 2^30 bytes.
    # This estimator counts in GB (10^9 bytes). 1 GiB = 1.074 GB, a 7% difference, so the estimate is
    # converted to GiB before the two are compared.
    measured = {1: (1.44, 26.0), 2: (2.01, 14.9), 4: (2.29, 9.3)}
    gib = 2 ** 30 / 1e9                                  # GB per GiB
    print("## Check against the measured 1-node runs (GPT 1.3B, job 29452172)\n")
    print("| TP | est. step s | measured | est. memory GiB | measured GiB (max allocated) |")
    print("|---|---|---|---|---|")
    for tp in (1, 2, 4):
        c = estimate(m13, 1, tp, 1, 1, 4, "none", 64)
        print("| %d | %.2f | %.2f | %.1f | %.1f |" % (tp, c["step_s"], measured[tp][0], c["mem_gb"] / gib,
                                                    measured[tp][1]))
    print("\nTP=1 step time matches by construction (it sets ACHIEVED_TFLOPS). The estimate misses most of "
          "the TP slowdown: smaller matrix multiplications run slower, which is not modelled; treat "
          "TP > 1 times as optimistic.\n")

    # --- 2. Dense: ~2.7B GPT (GPT-3 2.7B shape) on 4 nodes, for the Day 6 parallelism sweep
    m27 = gpt("GPT 2.7B", layers=32, hidden=2560, heads=32, vocab=GPT2_VOCAB)
    print("## Dense: %s on 4 nodes (16 GPUs), global batch 256 x 2048 tokens\n" % m27["name"])
    rows = sweep(m27, 4, 256, tps=(1, 2, 4, 8), pps=(1, 2, 4), eps=(1,), mbss=(1, 2, 4),
                 recomputes=("none", "full"))
    print_table(rows if show_all else shortlist(rows, ("tp", "pp"), 8))

    # --- 3. MoE: 1.3B base with 8 experts, top-2, on 4 nodes, for the Day 8 EP sweep
    moe = gpt("MoE 8x (1.3B base), top-2", layers=24, hidden=2048, heads=16, experts=8, topk=2,
              vocab=GPT2_VOCAB)
    dense_p, expert_p = params_per_gpu(moe, 1, 1, 1)
    print("## MoE: %s on 4 nodes, global batch 256 x 2048 tokens (%.1fB parameters in total)\n"
          % (moe["name"], (dense_p + expert_p) / 1e9))
    rows = sweep(moe, 4, 256, tps=(1, 2), pps=(1,), eps=(1, 2, 4, 8), mbss=(1, 2, 4),
                 recomputes=("none", "full"))
    print_table(rows if show_all else shortlist(rows, ("tp", "ep"), 6), moe=True)


if __name__ == "__main__":
    main()
