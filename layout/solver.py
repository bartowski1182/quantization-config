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
    # never quantized: an integer lookup table (DeepSeek-V4's ffn_gate_tid2eid) is copied through
    "i32": (1, 4),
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
    that breaks either share. With sub=None the solve is the two-multiplier one above.

    Item names are unique, an option is a (type, damage, bytes) tuple — hashable, since equal
    option lists are grouped by value — with integer bytes, and damage is finite. Every
    comparison is made on a value computed from the same operands by the same
    operations as the plain per-tensor solve (`tests/layout_solve_reference.py` keeps it and
    holds this one to it); three things are done once where that solve repeats them:

    - body tensors whose option lists are equal value for value and that `sub` treats alike take
      the same option at every (lam, mu, nu), so the least-cost option is found once per group;
    - the byte sums are integers, so they are summed per group (and kept as running totals in
      the greedy fill) rather than over every tensor, with the same results;
    - the greedy fill keeps each tensor's best move and re-rates a tensor only when its own
      choice moved, one of its options was struck, or the slack fell below its kept move's
      bytes — the first best move in items order, then option order, is the one taken, as in a
      full scan."""
    body = [n for n, _ in items if not is_embd_name(n)]
    body_set = set(body)
    opts_by = dict(items)
    sub_names = set(sub[0]) & body_set if sub else set()
    sub_frac = sub[1] if sub else 0.0

    # body tensors by (option list, sub membership): each group is (rows, members, in_sub), a row
    # per option (damage, bytes, off base) in the option order
    group_of, groups = {}, []
    embd_bytes = 0
    for name, opts in items:
        if name not in body_set:
            embd_bytes += opts[0][2]
            continue
        if not opts:
            raise ValueError("min() arg is an empty sequence")
        key = (tuple(opts), name in sub_names)
        g = group_of.get(key)
        if g is None:
            g = group_of[key] = len(groups)
            groups.append(([(o[1], o[2], o[0] != base) for o in opts], [], name in sub_names))
        groups[g][1].append(name)

    def pick(lam, mu, nu=0.0):
        """each group's least-cost option, the first in option order on a tie: (the option index
        per group, total bytes, body share at base, sub share at base)."""
        sel = []
        bb = at = sb = sa = 0
        for rows, members, in_sub in groups:
            m = (mu + nu) if in_sub else mu
            j = 0
            best = None
            for i, (d, b, off) in enumerate(rows):
                v = d + lam * b + (m * b if off else 0.0)
                if best is None or v < best:
                    best, j = v, i
            sel.append(j)
            _, b, off = rows[j]
            b *= len(members)
            bb += b
            if not off:
                at += b
            if in_sub:
                sb += b
                if not off:
                    sa += b
        return sel, embd_bytes + bb, (at / bb if bb else 1.0), (sa / sb if sb else 1.0)

    def solve_lam(mu, nu=0.0):
        lo, hi = 0.0, 1.0
        while pick(hi, mu, nu)[1] > budget and hi < 1e12:
            hi *= 4
        if pick(lo, mu, nu)[1] <= budget:
            return pick(lo, mu, nu)
        for _ in range(80):
            mid = (lo + hi) / 2
            if pick(mid, mu, nu)[1] <= budget:
                hi = mid
            else:
                lo = mid
        return pick(hi, mu, nu)

    def solve_mu(nu=0.0):
        mu_lo, mu_hi = 0.0, 1e-12
        ch = solve_lam(0.0, nu)
        if ch[2] < frac:
            while solve_lam(mu_hi, nu)[2] < frac and mu_hi < 1e3:
                mu_hi *= 4
            for _ in range(60):
                mid = (mu_lo + mu_hi) / 2
                if solve_lam(mid, nu)[2] >= frac:
                    mu_hi = mid
                else:
                    mu_lo = mid
            ch = solve_lam(mu_hi, nu)
        return ch

    ch = solve_mu()
    if sub_names and ch[3] < sub_frac:
        # an unreachable sub share ends on the largest nu tried, the closest solution from
        # above, exactly as the mu loop's own bound does
        nu_lo, nu_hi = 0.0, 1e-12
        while solve_mu(nu_hi)[3] < sub_frac and nu_hi < 1e3:
            nu_hi *= 4
        for _ in range(SUB_STEPS):
            mid = (nu_lo + nu_hi) / 2
            if solve_mu(mid)[3] >= sub_frac:
                nu_hi = mid
            else:
                nu_lo = mid
        ch = solve_mu(nu_hi)
    # greedy fill of the slack, keeping the majority
    chosen = {}
    for (_, members, _), j in zip(groups, ch[0], strict=True):
        for name in members:
            chosen[name] = opts_by[name][j]
    cur = {name: chosen[name] if name in body_set else opts[0] for name, opts in items}
    bb = sum(cur[n][2] for n in body)
    at = sum(cur[n][2] for n in body if cur[n][0] == base)
    sb = sum(cur[n][2] for n in sub_names)
    sa = sum(cur[n][2] for n in sub_names if cur[n][0] == base)
    tot_b = embd_bytes + bb

    def rate(name, slack):
        """the tensor's best move against `slack`: (damage saved per byte, option, bytes)."""
        c = cur[name]
        best = None
        for o in opts_by[name]:
            db = o[2] - c[2]
            dd = c[1] - o[1]
            if db <= 0 or db > slack or dd <= 0:
                continue
            r = dd / db
            if best is None or r > best[0]:
                best = (r, o, db)
        return best

    # the slack only falls, so a kept move stays its tensor's best while it still fits
    kept = [None] * len(body)
    stale = set(range(len(body)))
    while True:
        slack = budget - tot_b
        best_i = None
        for i, name in enumerate(body):
            k = kept[i]
            if i in stale or (k is not None and k[2] > slack):
                k = kept[i] = rate(name, slack)
            if k is not None and (best_i is None or k[0] > kept[best_i][0]):
                best_i = i
        stale.clear()
        if best_i is None:
            break
        name = body[best_i]
        o = kept[best_i][1]
        prev = cur[name]
        stale.add(best_i)
        n_bb = bb - prev[2] + o[2]
        n_at = at - (prev[2] if prev[0] == base else 0) + (o[2] if o[0] == base else 0)
        n_sb, n_sa = sb, sa
        if name in sub_names:
            n_sb = sb - prev[2] + o[2]
            n_sa = sa - (prev[2] if prev[0] == base else 0) + (o[2] if o[0] == base else 0)
        if ((n_at / n_bb if n_bb else 1.0) < frac
                or (sub_names and (n_sa / n_sb if n_sb else 1.0) < sub_frac)):
            opts_by[name] = [x for x in opts_by[name] if x is not o]
            continue
        cur[name] = o
        bb, at, sb, sa = n_bb, n_at, n_sb, n_sa
        tot_b += o[2] - prev[2]
    return {n: o[0] for n, o in cur.items()}
