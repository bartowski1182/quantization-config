"""Per-tensor type solver — the search half of the layout maps.

A port of the research campaign's `layout-search.py` (the parts the map
generator uses): the ggml block table, the candidate type lists, the
structural sensitivity prior lookup and the Lagrangian solver
`solve_majority`. The damage model is additive:

    damage(layout) = sum_i  s_i * r(t_i)

with `s_i` the tensor's sensitivity from the frozen cross-model prior and
`r(t)` the type's damage relative to q2_k. `solve_majority` keeps at least the
given fraction of body bytes at the base type while meeting a byte budget; the
budget may be infinite, in which case the fraction alone bounds the solution.

Pure stdlib and side-effect free: no I/O, no Docker, no subprocesses.
"""
from __future__ import annotations

import re

# ggml block size (elements) and bytes per block
BLOCK = {
    "q2_k": (256, 84), "q3_k": (256, 110), "q4_k": (256, 144), "q5_k": (256, 176),
    "q6_k": (256, 210), "q8_0": (32, 34), "iq1_s": (256, 50), "iq1_m": (256, 56),
    "iq2_xxs": (256, 66), "iq2_xs": (256, 74), "iq2_s": (256, 82), "iq3_xxs": (256, 98),
    "iq3_s": (256, 110), "iq4_xs": (256, 136), "iq4_nl": (32, 18),
    "f16": (1, 2), "bf16": (1, 2), "f32": (1, 4),
    # legacy/fallback types the built-in heuristic can still emit in a dry run
    "q4_0": (32, 18), "q4_1": (32, 20), "q5_0": (32, 22), "q5_1": (32, 24), "mxfp4": (32, 17),
}
K_TYPES = ["q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0"]
IQ_TYPES = ["iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_xs"]
ALL_TYPES = IQ_TYPES + K_TYPES
NO_IMATRIX_OK = {"q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0", "iq3_s", "iq4_xs", "iq4_nl", "f16", "f32"}

# embedding-class tensors: chosen by the embedding rule, never part of the body
EMBD_KINDS = ("token_embd", "output", "per_layer_token_embd")


def is_embd_name(name):
    return name.replace(".weight", "") in EMBD_KINDS


def tensor_bytes(t, ne0, rows):
    blk, bpb = BLOCK[t]
    if ne0 % blk:
        raise ValueError(f"ne0 {ne0} not a multiple of block {blk} for {t}")
    return rows * (ne0 // blk) * bpb


def bits_per_weight(ty):
    return 8.0 * BLOCK[ty][1] / BLOCK[ty][0]


def band(layer, n_layer):
    if layer == 0:
        return "first"
    if layer == n_layer - 1:
        return "last"
    rel = layer / (n_layer - 1)
    return "early" if rel < 0.25 else ("mid" if rel < 0.75 else "late")


def dense_kind(kind):
    """map MoE kinds onto the dense ffn kinds for the structural prior."""
    return re.sub(r"^(ffn_(?:down|gate|up|gate_up))_(?:exps|shexp)$", r"\1", kind)


# upstream's fused spellings of kinds the prior has cells for: one tensor that is its parts
# laid side by side. A cell is a per-tensor damage (the body solve prices a tensor at
# s * r(type) whatever its size), so a fused tensor with no cell of its own is valued at the
# sum of its parts' cells. Exactly these four; a part is never itself resolved through
# this table
FUSED_KINDS = {
    "ffn_gate_up": ("ffn_gate", "ffn_up"),
    "attn_qkv_gate": ("attn_qkv", "attn_gate"),
    "attn_qkv": ("attn_q", "attn_k", "attn_v"),
    "ssm_beta_alpha": ("ssm_beta", "ssm_alpha"),
}


def _cell(prior, kind_prior, lk, kind, b):
    """the banded cell, else the kind's own cell, else None."""
    key = (lk, kind, b)
    if key in prior:
        return prior[key]
    k2 = (lk, kind)
    if k2 in kind_prior:
        return kind_prior[k2]
    return None


def prior_value(prior, kind_prior, t, n_layer):
    # layout/coverage.py repeats this chain to report which kinds reach the median fallback
    # below; a change to it has to be mirrored there
    lk, kind, b = t["lk"], dense_kind(t["kind"]), band(t["layer"], n_layer)
    s = _cell(prior, kind_prior, lk, kind, b)
    if s is not None:
        return s
    # a fused kind: the sum of its parts' cells, each by the same two steps under the
    # tensor's own layer-kind and band — every part or none
    parts = [_cell(prior, kind_prior, lk, p, b) for p in FUSED_KINDS.get(kind, ())]
    if parts and None not in parts:
        return sum(parts)
    # unknown kind: the median of the Qwen-fit attn / gdn cells, for every class — the dense
    # table is a second fit and must not move any other class's maps
    vals = sorted(v for k, v in prior.items() if k[0] is not None and k[0] != "dense")
    return vals[len(vals) // 2]


# outer bisection steps of the sub-group multiplier (the mu/lam solve runs nested inside
# each one, so the count trades the sub share's precision against the whole solve's runtime)
SUB_STEPS = 30


def solve_majority(items, budget, base, frac, sub=None):
    """two-multiplier Lagrangian: every tensor picks argmin damage + lam*bytes + mu*bytes*[type != base]
    (embedding items have one fixed option). lam is bisected to meet the byte budget; mu is
    raised until at least `frac` of body bytes sit at `base`. Crushing below base and bumping
    above it are both available, so a crush can fund a bump. Greedy fill of the slack at the end.

    `budget` may be float("inf"): nothing exceeds it, lam settles at 0 and the greedy fill
    spends against an infinite slack, so `frac` is the only bound on the solution.

    `sub` is an optional (names, sub_frac) second share constraint: at least `sub_frac` of the
    chosen bytes of the body items in `names` must sit at `base`, measured exactly as `frac`
    measures the whole body (a tensor crushed below base counts as off base). It is carried by a
    third multiplier nu, charged on a `names` item whose type is not `base` and bisected around
    the mu/lam solve only when that solve falls short of it; the greedy fill rejects any move
    that breaks either share. With sub=None the solve is the two-multiplier one above."""
    body = [n for n, _ in items if not is_embd_name(n)]
    opts_by = dict(items)
    sub_names = set(sub[0]) & set(body) if sub else set()
    sub_frac = sub[1] if sub else 0.0

    def pick(lam, mu, nu=0.0):
        ch = {}
        for name, opts in items:
            if name in body:
                m = (mu + nu) if name in sub_names else mu
                ch[name] = min(opts, key=lambda o: o[1] + lam * o[2] + (m * o[2] if o[0] != base else 0.0))
            else:
                ch[name] = opts[0]
        return ch

    def stats(ch):
        tot = sum(o[2] for o in ch.values())
        bb = sum(ch[n][2] for n in body)
        at = sum(ch[n][2] for n in body if ch[n][0] == base)
        return tot, (at / bb if bb else 1.0)

    def sub_share(ch):
        sb = sum(ch[n][2] for n in sub_names)
        sa = sum(ch[n][2] for n in sub_names if ch[n][0] == base)
        return sa / sb if sb else 1.0

    def solve_lam(mu, nu=0.0):
        lo, hi = 0.0, 1.0
        while stats(pick(hi, mu, nu))[0] > budget and hi < 1e12:
            hi *= 4
        if stats(pick(lo, mu, nu))[0] <= budget:
            return pick(lo, mu, nu)
        for _ in range(80):
            mid = (lo + hi) / 2
            if stats(pick(mid, mu, nu))[0] <= budget:
                hi = mid
            else:
                lo = mid
        return pick(hi, mu, nu)

    def solve_mu(nu=0.0):
        mu_lo, mu_hi = 0.0, 1e-12
        ch = solve_lam(0.0, nu)
        if stats(ch)[1] < frac:
            while stats(solve_lam(mu_hi, nu))[1] < frac and mu_hi < 1e3:
                mu_hi *= 4
            for _ in range(60):
                mid = (mu_lo + mu_hi) / 2
                if stats(solve_lam(mid, nu))[1] >= frac:
                    mu_hi = mid
                else:
                    mu_lo = mid
            ch = solve_lam(mu_hi, nu)
        return ch

    ch = solve_mu()
    if sub_names and sub_share(ch) < sub_frac:
        # an unreachable sub share ends on the largest nu tried, the closest solution from
        # above, exactly as the mu loop's own bound does
        nu_lo, nu_hi = 0.0, 1e-12
        while sub_share(solve_mu(nu_hi)) < sub_frac and nu_hi < 1e3:
            nu_hi *= 4
        for _ in range(SUB_STEPS):
            mid = (nu_lo + nu_hi) / 2
            if sub_share(solve_mu(mid)) >= sub_frac:
                nu_hi = mid
            else:
                nu_lo = mid
        ch = solve_mu(nu_hi)
    # greedy fill of the slack, keeping the majority
    cur = dict(ch)
    tot_b = stats(cur)[0]
    while True:
        slack = budget - tot_b
        best = None
        for name in body:
            c = cur[name]
            for o in opts_by[name]:
                db = o[2] - c[2]
                dd = c[1] - o[1]
                if db <= 0 or db > slack or dd <= 0:
                    continue
                r = dd / db
                if best is None or r > best[0]:
                    best = (r, name, o)
        if best is None:
            break
        _, name, o = best
        prev = cur[name]
        cur[name] = o
        if stats(cur)[1] < frac or (sub_names and sub_share(cur) < sub_frac):
            cur[name] = prev
            opts_by[name] = [x for x in opts_by[name] if x is not o]
            continue
        tot_b += o[2] - prev[2]
    return {n: o[0] for n, o in cur.items()}
