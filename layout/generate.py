"""Per-tensor layout maps: pins, the embedding rule, and the body solve.

Given a model's q8_0 dry-run inventory, the ftype's own dry-run inventory and
the imatrix's tensor list, this module produces the text of one llama-quantize
`--tensor-type-file` plus the metadata describing how it was built:

  * pins, in three classes and in this order — class A, every quantizable tensor
    the imatrix does not cover (an IQ type on one aborts llama-quantize): a whole
    block the request's MTP detection names is pinned to q4_0, any other one (a
    single tensor, or a whole block not detected as MTP) to the ftype's
    imatrix-free floor; class B, every weight whose ne0 is not a multiple of 256
    (embeddings included), pinned to the type the ftype's own dry run fell back
    to, which is exactly what the built-in heuristic would have chosen, so the
    map is byte-neutral there — the per-layer embedding table excepted where
    that fallback is iq4_nl: its line says q4_0, the same bytes (table_type);
    class C, every tiny body tensor (at or under
    TINY_PARAMS parameters, or under TINY_SHARE of the body's parameters),
    pinned to f32. All three classes stay out of the
    body solve and out of the embedding rule, and pins are the first lines of
    the file: in llama-quantize the first matching pattern wins.
  * the embedding rule: each embedding-class tensor (token_embd / output /
    per_layer_token_embd) is placed by its share of the predicted file — at or
    below EMBD_LO to q8_0, at or above EMBD_HI to the target-based rule's type
    for the ftype and tied/untied, between them one notch above that rule, except
    that at the Q4 rungs and above the notch never exceeds the heuristic's own
    type for the tensor. IQ2_S on a MoE body keeps no table at q8_0 for being small
    (MOE_RUNGS): one below EMBD_LO goes one notch above the rule like the middle band.
  * the body rule (every model class at every share rung; plain dense
    all-attention models without per-layer embeddings are solved from the prior's
    own dense table, the `dense|...` cells, while per-layer-embedding models
    (Gemma-E) classify as dense but stay on the pooled cells): the ftype-identity search — the base type is a floor and the rung is the tier's
    minimum share of body bytes held at it (S/M/L in TIER_SHARE), with no byte
    budget at all; everything above that share is spent by damage per byte from
    the frozen cross-model prior and the bitrate falls where it falls. On a MoE body
    IQ2_S is a rung of its own (MOE_RUNGS): base type iq2_s, not iq2_xs, at a share of
    0.87, not its tier's.
  * K-quant ftypes never receive IQ types; on MoE and per-layer-embedding models
    an IQ ftype (except IQ4_NL, which stays repackable) may also crush below the
    base type, in a two-pass solve: bump-only at the rung's share, then re-solved
    at those bytes with the crush candidates allowed, the share still held.
  * the expert cap, on a MoE body only and per ftype (EXPERT_CAP; every ftype it
    does not name is uncapped): a routed expert (`ffn_{down,gate,up,gate_up}_exps`;
    every `*_shexp` is skeleton) may rise at most N types above the base type, and a
    minimum share of the routed experts' bytes stays at the base type beside the
    tier's whole-body share, in both passes of the solve.
  * both shares are defaults: a caller may give build_map a body share and an expert
    share of its own for one map, every other rule as it is. Where that changes the map
    the record lists each that is not the default's beside it (`share_overrides`); where
    it does not, the map is the default one and recorded as it.
  * the gate/up back fill, a pass over the finished solve on a MoE body of a listed
    GGUF architecture at a listed ftype (GATEUP_BACK_ARCHS / GATEUP_BACK_FTYPES — IQ2_M
    and IQ2_S on qwen35moe and qwen4exp): the bytes the solve put above the base type on
    the routed gate and up experts are re-spent one IQ notch up from the last layer
    backwards, so the file never grows and the body's base share is no longer held at
    the rung's but measured off the final map (below it on every measured map), which
    the record says. Without an architecture it never acts.
  * the dense Q4_K_M rule, over the finished solve of a dense body without per-layer
    embeddings, at Q4_K_M alone: a plain body carries one type per kind on every layer for
    the seven DENSE_FIXED_TYPES kinds, every other line as the solve and the embedding rule
    left it; a body with `shortconv` tensors in a block carries, on every line that is not
    a pin, the type the ftype's own dry run gave the tensor. The body's base share is then
    measured off the final map, not held at the rung's, and the record names the rule and,
    for a plain body, the kinds it typed. A plain body with none of the seven kinds solved
    is the solve's map, and recorded as one.

Stdlib only and free of I/O beyond reading the packaged prior: the caller runs
the dry runs and writes the files.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, NamedTuple

from . import LayoutError
from .solver import (
    ALL_TYPES,
    EMBD_KINDS,
    IQ_TYPES,
    K_TYPES,
    NO_IMATRIX_OK,
    bits_per_weight,
    prior_value,
    solve_majority,
    tensor_bytes,
)

# the embedding-class names have one definition, solver.EMBD_KINDS, which is also what
# solve_majority uses to decide what is body
EMBD = {k + ".weight" for k in EMBD_KINDS}
# the recipe for a draft-only MTP/NextN block: a block is MTP because the model's MTP
# detection said so, never because of the pin's shape. The quantize command line pins those
# blocks the same way, and the map's line agrees with it so the map alone reproduces the file
BLOCK_PIN_TYPE = "q4_0"
SRC_TYPES = {"bf16", "f16", "f32"}


def quantizable(t) -> bool:
    """True for a tensor the dry run quantized or promoted: a source dtype that
    came out as something other than itself and not at half precision. bf16
    converted to f16 for a shape no block type fits is copied through — neither
    pinned nor solved; a promotion to f32 stays a class-C candidate as before."""
    return t["src"] in SRC_TYPES and t["type"] != t["src"] and t["type"] not in ("f16", "bf16")


# a body tensor at or under this many parameters, or under this share of the body's own
# parameter count, is kept at full precision instead of being solved like a real weight: the
# absolute term costs at most 1 MiB per tensor at f32, the share term at most 4 bytes times
# one-millionth of the body, so the floor keeps separating structural tensors from real
# projections as models grow without the cost growing with them
TINY_PARAMS = 1 << 18
TINY_SHARE = 1e-6

# ftype -> (base tensor type, family). Beware llama-quantize's naming: ftype iq2_s produces
# IQ2_XS tensors, iq2_m produces IQ2_S, iq3_xs/iq3_m produce IQ3_S. The base type of a map is
# rung_of's, which on a `moe` body can be another one (MOE_RUNGS).
FTYPES = {
    "iq1_s": ("iq1_s", "iq"), "iq1_m": ("iq1_m", "iq"),
    "iq2_xxs": ("iq2_xxs", "iq"), "iq2_xs": ("iq2_xs", "iq"), "iq2_s": ("iq2_xs", "iq"), "iq2_m": ("iq2_s", "iq"),
    "iq3_xxs": ("iq3_xxs", "iq"), "iq3_xs": ("iq3_s", "iq"), "iq3_s": ("iq3_s", "iq"), "iq3_m": ("iq3_s", "iq"),
    "q2_k": ("q2_k", "k"), "q2_k_s": ("q2_k", "k"),
    "q3_k_s": ("q3_k", "k"), "q3_k_m": ("q3_k", "k"), "q3_k_l": ("q3_k", "k"),
    "q4_k_s": ("q4_k", "k"), "q4_k_m": ("q4_k", "k"),
    "q5_k_s": ("q5_k", "k"), "q5_k_m": ("q5_k", "k"), "q6_k": ("q6_k", "k"),
    "iq4_xs": ("iq4_xs", "iq"), "iq4_nl": ("iq4_nl", "iq"),
    # the virtual rungs: llama-quantize has no such ftype — the dry run and the quantize
    # command use the base ftype the caller resolves (Q4_K_M / Q6_K), and the map covers
    # every body tensor, so that ftype only sets the pins' fallback types
    "q6_k_s": ("q6_k", "k"), "q4_k_l": ("q4_k", "k"), "q6_k_l": ("q6_k", "k"),
}
# every ftype is the same recipe — a share rung (`ident`): the embedding class placed by the
# share rule, the body solved at the rung's minimum base share of body bytes with no byte
# budget at all. There is no per-ftype exception left.
BODY_TYPES = {"iq4_nl": ["iq4_nl", "q5_k", "q6_k", "q8_0"]}  # keep IQ4_NL files repackable: no q4_k/iq4_xs in the body

# tier -> the minimum share of body bytes that stays at the base type. S is "the base type
# with a few choice bumps", L several high-value bumps, M in between; the rung is that share
# and nothing else — there is no byte budget, and the bitrate is reported, not targeted.
TIER_SHARE = {"S": 0.90, "M": 0.70, "L": 0.50}
TIER_S = {"q3_k_s", "q4_k_s", "q2_k_s", "q5_k_s", "q6_k_s", "iq3_xs", "iq2_xs", "iq4_xs"}
TIER_L = {"q3_k_l", "iq3_m", "q4_k_l", "q6_k_l"}
# every other share ftype (q3_k_m, q4_k_m, q2_k, q5_k_m, q6_k, iq3_s, iq3_xxs, iq2_s,
# iq2_m, iq2_xxs, iq4_nl, iq1_s, iq1_m) is tier M


class Rung(NamedTuple):
    """what a rung is on one body class: the base type, the minimum share of body bytes held
    at it, and the file share at or under which an embedding-class table is kept at q8_0
    (0.0 keeps none there: a table's share is always above it)."""

    base: str
    share: float
    embd_lo: float


# the ftypes that are another rung on a `moe` body than on every other class. The tier's name
# does not change with it, and neither does the imatrix-free floor, which is FTYPES' base's
# (no_imatrix_type): the dry run's command line is written before a map knows the body class,
# so an entry's base must have the same floor as FTYPES' for that ftype
MOE_RUNGS: dict[str, Rung] = {"iq2_s": Rung("iq2_s", 0.87, 0.0)}


def rung_of(ftype: str, body_class: str) -> Rung:
    """the ftype's rung on a body class: its MOE_RUNGS entry on a `moe` body, else FTYPES'
    base type at its tier's share, with the EMBD_LO threshold every rung shares."""
    ft = ftype.lower()
    if body_class == "moe" and ft in MOE_RUNGS:
        return MOE_RUNGS[ft]
    return Rung(FTYPES[ft][0], TIER_SHARE[tier_of(ft)], EMBD_LO)


# the routed experts the expert cap names, cuts and measures, upstream's fused gate+up spelling
# included; a shared expert (every `*_shexp`, the fused one too) is an ordinary skeleton tensor.
# Deliberately wider than classify's MoE test, which decides the body class on its own
EXPERT_KIND = re.compile(r"ffn_(down|gate|up|gate_up)_exps$")
# the expert cap, on a `moe` body only and inert on every other class, per ftype as
# (notches, share): a solved routed expert's candidate types above the base type stop at the
# next `notches` types up (the crush candidates at or below the base type are untouched), and
# at least `share` of the solved routed experts' chosen bytes sit at the base type, a second
# constraint beside the tier's whole-body share. Only ftypes measured capped are here; IQ3_S was
# too and is left out on purpose, its capped map being worse for its size than its neighbours'.
# Every other ftype is uncapped (EXPERT_OFF: no notch cut, no expert share)
EXPERT_CAP: dict[str, tuple[int, float]] = {
    "q3_k_m": (1, 0.90), "q4_k_m": (1, 0.80), "q5_k_m": (1, 0.90), "iq4_nl": (1, 0.90),
    "q3_k_l": (1, 0.70), "iq3_m": (1, 0.70), "q4_k_l": (1, 0.70),
}
EXPERT_OFF: tuple[int, float | None] = (0, None)


class _FromTable:
    """build_map's default for a cap knob: the value EXPERT_CAP holds for the ftype."""

    def __repr__(self) -> str:
        return "FROM_TABLE"


FROM_TABLE = _FromTable()


def expert_cap_of(ftype: str) -> tuple[int, float | None]:
    """the ftype's (expert_notches, expert_share) from EXPERT_CAP; EXPERT_OFF when uncapped."""
    return EXPERT_CAP.get(ftype.lower(), EXPERT_OFF)


# the back fill of the routed gate and up experts: on a `moe` body of one of these GGUF
# architectures at one of these ftypes, a pass over the finished solve takes back the bytes
# the solve put above the base type on the solved `ffn_gate_exps` / `ffn_up_exps` (never
# `ffn_down_exps`, the fused `ffn_gate_up_exps`, a `*_shexp` or a pinned tensor), sets each of
# them above the base type to the base type, and re-spends those bytes one IQ notch up, a
# layer's gate and up together, from the last layer backwards — stopping at the first layer
# that does not fit, so the file never grows. The base share of body bytes is then measured
# off the final map and no longer held at the rung's share — below it on every measured
# map — which the record says
GATEUP_BACK_ARCHS = frozenset({"qwen35moe", "qwen4exp"})
GATEUP_BACK_FTYPES = frozenset({"iq2_m", "iq2_s"})
GATEUP_BACK_KIND = re.compile(r"ffn_(gate|up)_exps$")


def gateup_back_applies(ftype: str, body_class: str, architecture: str | None) -> bool:
    """True when the back fill acts: a `moe` body, a listed architecture, a listed ftype."""
    return (body_class == "moe" and architecture in GATEUP_BACK_ARCHS
            and ftype.lower() in GATEUP_BACK_FTYPES)


def gateup_back(choice: dict, tensors: dict, base: str) -> dict | None:
    """the back fill over a finished solve, in place on `choice` (tensor name -> type).

    `tensors` maps each solved gate/up routed expert's name to its inventory entry (with
    its `layer`, `ne0` and `rows`). The budget is the bytes those tensors hold above
    `base`; each of them above `base` goes to `base`, and one below it (crushed) keeps its
    type, funds nothing and is never lifted. Then, from the highest layer down, a layer's
    tensors at `base` go together to the next IQ type above it while the layer's cost fits
    in what is left of the budget; the first layer that does not fit ends the fill. A layer
    whose tensors were all crushed has nothing at `base` to lift: it is passed over and the
    fill goes on to the layer before it, so the lifted layers can have a gap. Returns
    the record — the lift type, the budget, the bytes spent and the lifted layers in
    ascending order — or None when no tensor's type changed.
    """
    lift = IQ_TYPES[IQ_TYPES.index(base) + 1]
    bpw = bits_per_weight

    def nbytes(name, ty):
        t = tensors[name]
        return tensor_bytes(ty, t["ne0"], t["rows"])

    before = {name: choice[name] for name in tensors}
    budget = 0
    for name in tensors:
        if bpw(choice[name]) > bpw(base) + 1e-9:
            budget += nbytes(name, choice[name]) - nbytes(name, base)
            choice[name] = base
    by_layer = defaultdict(list)
    for name in tensors:
        if choice[name] == base:
            by_layer[tensors[name]["layer"]].append(name)
    spent, lifted = 0, []
    for layer in sorted(by_layer, reverse=True):
        names = by_layer[layer]
        cost = sum(nbytes(name, lift) - nbytes(name, base) for name in names)
        if spent + cost > budget:
            break
        for name in names:
            choice[name] = lift
        spent += cost
        lifted.append(layer)
    if all(choice[name] == ty for name, ty in before.items()):
        return None
    return {"type": lift, "budget": budget, "spent": spent, "layers": sorted(lifted)}


# the hyper-connection mixers kept at full precision: at these ftypes a quantizable body tensor
# of one of these kinds outside every block the MTP detection names carries a bf16 line
# instead of the type the map gave it — a solved type, a shape pin's fallback or an
# imatrix-free floor (a tiny one keeps its f32 line). Keyed on the kind, never on an
# architecture: the up and down-inject mixers, and the older converter's down spelling. The
# solve runs as it would without the rule, these tensors in it, so every other tensor's type
# is unchanged; the byte prediction counts them at bf16, and so do the body's shares and
# bitrate, over the whole solved body as without the rule — a bf16 line is off the base type.
# An MTP block keeps its block line, which comes first
HC_BF16_KINDS = frozenset({"hc_attn_up", "hc_ffn_up", "hc_attn_down_inject",
                           "hc_ffn_down_inject", "hc_attn_down", "hc_ffn_down"})
HC_BF16_FTYPES = frozenset({"q5_k_m", "q6_k_s", "q6_k", "q6_k_l"})
HC_BF16_TYPE = "bf16"
# the record's bytes note, when a pinned tensor carries the rule's bf16 line: that tensor is
# outside both byte figures but is not the same type in both files
HC_PINNED_NOTE = ", but for the pinned tensors under hc_bf16 — bf16 here, the heuristic's type there"


def hc_bf16_names(ftype: str, inv, mtp_blocks: Iterable[int], fixed: Iterable[str] = ()) -> list[str]:
    """the tensors the hyper-connection rule puts at bf16 for one ftype, in file order:
    none off HC_BF16_FTYPES; else every quantizable `blk.N.<kind>.weight` with a kind in
    HC_BF16_KINDS, N outside `mtp_blocks`, and not one of the `fixed` (tiny, f32) names."""
    if ftype.lower() not in HC_BF16_FTYPES:
        return []
    by_name = {t["name"]: t for t in inv}
    fixed = set(fixed)
    return [name for name in hc_body_names(by_name, mtp_blocks)
            if quantizable(by_name[name]) and name not in fixed]


def hc_body_names(names: Iterable[str], mtp_blocks: Iterable[int]) -> list[str]:
    """the `blk.N.<kind>.weight` names with a kind in HC_BF16_KINDS and N outside
    `mtp_blocks`, in the order given — the name alone picks them: the kind is matched
    whole, so `hc_*_norm`, the older `hc_*_inject`, `output_hc_*` and `nextn.hc_head_*`
    never qualify. The map rule narrows these to the quantizable ones of a dry run; a
    Q8_0 command line pins them all, a source's names being all it reads."""
    mtp = {int(b) for b in mtp_blocks}
    out = []
    for name in names:
        m = re.match(r"blk\.(\d+)\.(.+)\.weight$", name)
        if m and m.group(2) in HC_BF16_KINDS and int(m.group(1)) not in mtp:
            out.append(name)
    return out


# the dense Q4_K_M rule: on a `dense` body with no per-layer embedding table, at this ftype
# and no other (the virtual q4_k_l included, a rung of its own), a pass over the finished
# solve. A plain body: every solved tensor of one of these kinds, matched whole, carries the
# kind's type on every layer; a solved tensor of any other kind keeps the solve's type, the
# embeddings the embedding rule's. A body with a `blk.N.shortconv.*` tensor: every solved
# tensor and every embedding the embedding rule placed carries the type the ftype's own dry
# run gave it, the built-in heuristic's. It stays a map rather than no map: a canary map arm
# without one is judged as the map failing, for every size. The pins of all three classes
# keep their lines under both. The rung's share no longer holds the body: its base share is
# measured off the final map, and `dense_rule` in the record names the rule that made it,
# `dense_kinds` what the fixed one typed. A plain body where it typed nothing (every tensor
# of the seven kinds pinned, or none of them in the model) is the solve's map: no rule named
DENSE_RULE_FTYPE = "q4_k_m"
DENSE_FIXED = "dense-by-kind"
CONV_HEURISTIC = "conv-heuristic"
DENSE_FIXED_TYPES = {
    "ffn_down": "q5_k", "attn_output": "q5_k", "attn_k": "q5_k", "attn_v": "q5_k",
    "ffn_up": "q4_k", "ffn_gate": "q4_k", "attn_q": "q4_k",
}
CONV_NAME = re.compile(r"blk\.\d+\.shortconv\.")


def dense_rule(ftype: str, body_class: str, names: Iterable[str]) -> str | None:
    """the rule that types a body at DENSE_RULE_FTYPE, from its class and every tensor name
    of the inventory: CONV_HEURISTIC for a `dense` body with a `shortconv` tensor in a block,
    DENSE_FIXED for any other `dense` body, None for a model with a per-layer embedding
    table, every other class and every other ftype."""
    names = set(names)
    if ftype.lower() != DENSE_RULE_FTYPE or body_class != "dense" or TABLE_NAME in names:
        return None
    return CONV_HEURISTIC if any(CONV_NAME.match(n) for n in names) else DENSE_FIXED


def fixed_kinds(inv, solved) -> dict[str, dict]:
    """what the fixed rule typed, in DENSE_FIXED_TYPES' order: a kind with a tensor in
    `solved` -> its type, how many tensors carry it by the rule, and how many `other` tensors
    of the kind the rule left alone (pinned, or copied through). `inv` is annotated."""
    out = {}
    for kind, ty in DENSE_FIXED_TYPES.items():
        names = [t["name"] for t in inv if t["kind"] == kind]
        n = sum(name in solved for name in names)
        if n:
            out[kind] = {"type": ty, "tensors": n, "other": len(names) - n}
    return out


# the per-layer embedding table, when it is not 256 wide and the shape fallback would make it
# iq4_nl, is q4_0 instead: the same bytes, the same quality and speed as measured, and the
# more widely supported type. Keyed on the tensor's name, never on an architecture; every
# other tensor with an iq4_nl fallback keeps it, and at IQ4_NL iq4_nl is the type the name
# asks for, not a fallback
TABLE_NAME = "per_layer_token_embd.weight"
TABLE_FROM = "iq4_nl"
TABLE_TYPE = "q4_0"


def table_type(ftype: str, name: str, ty: str) -> str:
    """the type a shape pin's line carries for `name`, given the type `ty` the ftype's own
    dry run fell back to: TABLE_TYPE for the per-layer table where that is iq4_nl at any
    ftype but IQ4_NL, `ty` for everything else."""
    if name == TABLE_NAME and ty == TABLE_FROM and ftype.lower() != "iq4_nl":
        return TABLE_TYPE
    return ty


# the embedding-class thresholds, as a share of the predicted file: at or below EMBD_LO a
# table is cheap enough to keep at q8_0 (but on a rung whose own threshold in MOE_RUNGS says
# otherwise: there it takes the notch of the tables between the two), at or above EMBD_HI it
# dominates the file and stays on the target-based rule, between them it moves one notch up
# this ladder — at the Q4 rungs and above capped at the heuristic's own type for the tensor,
# which the notch never exceeds
EMBD_LO, EMBD_HI = 0.03, 0.15
EMBD_LADDER = ["q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0"]

PRIOR_PATH = Path(__file__).with_name("prior.json")
# identical to research/layout-maps/scripts/layout-prior.json, and what that campaign's
# --dump-prior writes: the cells fit from its measurement CSV plus the named, measured kind
# cells the rebuild itself carries. A cell is never edited into the file alone.
PRIOR_NAME = "layout/prior.json"
GENERATOR = "auto_quant_v2.layout"
# the files whose content defines what a map is: the prior and the three rule modules.
_KEY_SOURCES = ("dryrun.py", "generate.py", "solver.py")


def _rule_digest(src: str) -> str:
    """one rule module's contribution to the key: the module's AST dump with every
    docstring removed, so comments, docstrings and formatting are invisible to it."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)):
            continue
        body = node.body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


@lru_cache(maxsize=None)
def generator_key() -> str:
    """the generator's content key: the first 16 hex characters of a SHA-256 over
    prior.json's bytes and the docstring-stripped AST dump of each rule module, in
    that order. Comments, docstrings and formatting do not move it; any change to a
    constant, a table, a rule or the solver does."""
    h = hashlib.sha256()
    h.update(PRIOR_PATH.read_bytes())
    for name in _KEY_SOURCES:
        h.update(_rule_digest(Path(__file__).with_name(name).read_text()).encode())
    return h.hexdigest()[:16]


class Prior(NamedTuple):
    """the frozen cross-model prior: kind x band cells, kind cells and r(t)."""

    prior: dict
    kind_prior: dict
    r: dict
    raw: dict


@dataclass
class Pins:
    """the three pin classes, in file order; `shape` maps a class-B pattern to its tensor,
    `fixed` a class-C pattern to the type its line carries, and `mtp_blocks` holds the block
    ids the model's MTP detection named."""

    patterns: list[str] = field(default_factory=list)
    why: dict[str, str] = field(default_factory=dict)
    shape: dict[str, str] = field(default_factory=dict)
    fixed: dict[str, str] = field(default_factory=dict)
    mtp_blocks: frozenset[int] = frozenset()

    @property
    def class_a(self) -> list[str]:
        """the no-imatrix pins — the only ones that go on a dry-run command line."""
        return [p for p in self.patterns if p not in self.shape and p not in self.fixed]

    def class_a_types(self, ftype: str) -> list[tuple[str, str]]:
        """the class-A pins as (pattern, type) for one ftype, in file order.

        The patterns themselves are ftype-independent; the type is not — a whole
        block the MTP detection named goes to BLOCK_PIN_TYPE, every other class-A
        pin (a single tensor, or a whole block not detected as MTP) to the ftype's
        imatrix-free floor.
        """
        floor = no_imatrix_type(ftype)
        return [(p, BLOCK_PIN_TYPE if block_id(p) in self.mtp_blocks else floor)
                for p in self.class_a]


@dataclass
class MapResult:
    lines: list[str]
    text: str
    info: dict
    variant: str


def load_prior(path=None) -> Prior:
    """the packaged prior.json (or another copy of it) as a Prior."""
    if path is None:
        return _load_prior_cached(PRIOR_PATH)
    return _load_prior(Path(path))


def _load_prior(path: Path) -> Prior:
    d = json.loads(path.read_text())

    def key(s):
        p = s.split("|")
        return tuple(None if x == "-" else x for x in p)

    return Prior({key(k): v for k, v in d["prior"].items()},
                 {key(k): v for k, v in d["kind_prior"].items()},
                 d["r"], d)


@lru_cache(maxsize=None)
def _load_prior_cached(path: Path) -> Prior:
    return _load_prior(path)


def supported_ftypes() -> list[str]:
    """the ftypes the generator can build a map for, upper-case."""
    return [ft.upper() for ft in FTYPES]


def maps_apply(quant_base: str) -> bool:
    """True when a layout map changes anything for this ftype.

    Every ftype the generator knows is a share rung, so this is exactly
    membership in FTYPES. Q8_0, the legacy and full-precision types, and the
    `_L` names with no rung under maps (Q5_K_L, Q2_K_L, Q3_K_XL) are False.
    """
    return quant_base.lower() in FTYPES


def covered_names(tensor_names: Iterable[str]) -> set[str]:
    """tensor names covered by an imatrix, from the imatrix GGUF's tensor list."""
    return {re.sub(r"\.(in_sum2|in_sum|counts)$", "", n) for n in tensor_names}


def tier_of(ft: str) -> str:
    """the ftype's rung tier: S, M or L."""
    ft = ft.lower()
    return "S" if ft in TIER_S else ("L" if ft in TIER_L else "M")


def notch_up(ty: str) -> str:
    """the next embedding type above `ty` on the embedding ladder (q8_0 is the top)."""
    for cand in EMBD_LADDER:
        if bits_per_weight(cand) > bits_per_weight(ty) + 1e-9:
            return cand
    return "q8_0"


def embd_rule(ftype, tied):
    """embedding class -> type, by target ftype and tied/untied;
    per_layer_token_embd follows token_embd. Monotone in the ftype's bitrate."""
    if ftype.startswith(("iq1", "iq2")):
        return {"token_embd": "q3_k"} if tied else {"token_embd": "q2_k", "output": "q4_k"}
    if ftype.startswith("q2_k"):
        return {"token_embd": "q4_k"} if tied else {"token_embd": "q2_k", "output": "q4_k"}
    if ftype.startswith(("q3_k", "iq3")):
        # untied IQ3: q3_k, not q2_k — token_embd q2_k costs ~12 % of a 9B IQ3_S file's KLD
        return {"token_embd": "q4_k"} if tied else {"token_embd": "q3_k", "output": "q4_k"}
    if ftype.startswith(("q4_k", "iq4")):
        # IQ4 shares Q4_K's line: without it an IQ4 rung falls back to the heuristic's
        # richer choice and gets a bigger embedding than Q4_K_M
        return {"token_embd": "q5_k"} if tied else {"token_embd": "q4_k", "output": "q6_k"}
    return None


def block_id(pattern: str) -> int | None:
    """the block id of a class-A whole-block pattern (`^blk\\.N\\.`), None for anything
    else — a single-tensor pattern ends in `$`."""
    m = re.fullmatch(r"\^blk\\\.(\d+)\\\.", pattern)
    return int(m.group(1)) if m else None


def no_imatrix_type(ftype: str) -> str:
    """the ftype's imatrix-free floor: the smallest type llama-quantize accepts without
    imatrix data, inside the ftype's own family, at or above the base type's bitrate.

    A function of the ftype alone, off FTYPES' base type: the pins it types go on the dry
    run's command line, before a body class is known.

    q2_k is excluded for Q2_K_S — llama-quantize requires an imatrix for q2_k tensors
    inside a Q2_K_S file.
    """
    ft = ftype.lower()
    if ft not in FTYPES:
        raise LayoutError(f"unsupported ftype {ftype}: choose from {', '.join(FTYPES)}")
    base, fam = FTYPES[ft]
    cands = list(IQ_TYPES if fam == "iq" else K_TYPES)
    if base not in cands:
        cands.append(base)
    cands = [ty for ty in cands if ty in NO_IMATRIX_OK
             and bits_per_weight(ty) >= bits_per_weight(base) - 1e-9]
    if ft == "q2_k_s":
        cands = [ty for ty in cands if ty != "q2_k"]
    if not cands:
        raise LayoutError(f"no imatrix-free type at or above {base} for ftype {ftype}")
    return min(cands, key=bits_per_weight)


def find_pins(inv_q8, covered: set[str], mtp_blocks: Iterable[int] = ()) -> Pins:
    """quantizable tensors the imatrix does not cover (+ ne0 % 256 != 0 weights) -> patterns.

    Three classes, in this order: class A — no imatrix data (a whole block, or a single tensor);
    an IQ type on them aborts llama-quantize, so a whole block the model's MTP detection names
    (`mtp_blocks`) is pinned to BLOCK_PIN_TYPE and every other class-A pin — a single tensor, or a
    whole block not detected as MTP — to the ftype's imatrix-free floor (resolved per ftype by
    build_map). Class B — a row width
    that is not a multiple of 256, covered or not, embeddings included; no K/IQ type applies to
    them at all, so they carry the type the ftype's own dry run fell back to (filled in per ftype
    by build_map) — but for the per-layer table, which carries q4_0 where that fallback is
    iq4_nl (table_type).
    Class C — a body tensor at or under TINY_PARAMS parameters, or under TINY_SHARE of the
    body's own parameter count; structurally sensitive and trivially cheap, so it is kept at f32.
    """
    mtp = frozenset(int(b) for b in mtp_blocks)
    quant = [t for t in inv_q8 if quantizable(t)]
    missing = [t["name"] for t in quant if t["name"] not in covered and t["name"] not in EMBD]
    by_block = defaultdict(list)
    for t in quant:
        m = re.match(r"blk\.(\d+)\.", t["name"])
        if m:
            by_block[int(m.group(1))].append(t["name"])
    ne0_of = {t["name"]: t["ne0"] for t in quant}
    pins, done, why = [], set(), {}
    for n in missing:
        m = re.match(r"blk\.(\d+)\.", n)
        if m:
            b = int(m.group(1))
            if all(x in missing for x in by_block[b]):
                if b not in done:
                    pins.append(f"^blk\\.{b}\\.")
                    done.add(b)
                    why[pins[-1]] = ("MTP block without imatrix data" if b in mtp
                                     else "block without imatrix data")
                continue
        # a name that is also not 256-wide is class B, not class A: a 256-block floor type
        # cannot apply to it at all
        if ne0_of[n] % 256:
            continue
        pins.append("^" + n.replace(".", "\\.") + "$")
        why[pins[-1]] = "no imatrix data"
    shape_pins = {}
    for t in quant:
        if t["ne0"] % 256:
            p = "^" + t["name"].replace(".", "\\.") + "$"
            pins.append(p)
            why[p] = (f"ne0={t['ne0']} not a multiple of 256"
                      + (", no imatrix data" if t["name"] in missing else "")
                      + (" (embedding: excluded from the embedding rule)" if t["name"] in EMBD else ""))
            shape_pins[p] = t["name"]
    body_params = sum(t["ne0"] * t["rows"] for t in quant if re.match(r"blk\.(\d+)\.", t["name"]))
    fixed_pins = {}
    for t in quant:
        name = t["name"]
        params = t["ne0"] * t["rows"]
        m = re.match(r"blk\.(\d+)\.", name)
        if (not m or (params > TINY_PARAMS and params >= TINY_SHARE * body_params)
                or name in missing or int(m.group(1)) in done):
            continue
        p = "^" + name.replace(".", "\\.") + "$"
        if p in shape_pins:
            continue
        pins.append(p)
        why[p] = f"tiny: {params:,} params, kept at f32"
        fixed_pins[p] = "f32"
    return Pins(pins, why, shape_pins, fixed_pins, mtp)


def annotate(inv, pin_res):
    """kind / layer / layer-kind / pinned flags."""
    # a block is linear when it holds an ssm_* tensor; attention spellings never decide it
    # (Qwen's GDN blocks carry attn_qkv, Ling's KDA blocks carry attn_q)
    blocks_ssm = {int(m.group(1)) for t in inv for m in [re.match(r"blk\.(\d+)\.ssm_", t["name"])] if m}
    blocks_body = {int(m.group(1)) for t in inv for m in [re.match(r"blk\.(\d+)\.", t["name"])]
                   if m and quantizable(t) and not any(p.search(t["name"]) for p in pin_res)}
    hybrid = any(b in blocks_ssm for b in blocks_body) and any(b not in blocks_ssm for b in blocks_body)
    for t in inv:
        t["pinned"] = any(p.search(t["name"]) for p in pin_res)
        t["quant"] = quantizable(t)
        t["kind"] = t["layer"] = t["lk"] = None
        m = re.match(r"blk\.(\d+)\.(.+)\.weight$", t["name"])
        if m:
            t["layer"] = int(m.group(1))
            t["kind"] = m.group(2)
            if hybrid:
                t["lk"] = "gdn" if t["layer"] in blocks_ssm else "attn"
        elif t["name"] in EMBD:
            t["kind"] = t["name"].replace(".weight", "")
    return inv


def classify(inv):
    kinds = {t["kind"] for t in inv if t["kind"]}
    if any(re.match(r"ffn_(down|gate|up)_exps$", k) for k in kinds):
        return "moe"
    if any(k.startswith("ssm_") for k in kinds):
        return "hybrid"
    return "dense"


def natural(name):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)]


def share_label(share: float) -> str:
    """a share as the variant label prints it: two decimals, or exactly where two would
    round it."""
    return f"{share:.2f}" if round(share, 2) == share else str(share)


def build_map(ftype, inv, pins: Pins, *, prior: Prior | None = None,
              model: str | None = None, imatrix: str | None = None,
              share: float | None = None,
              expert_notches: int | _FromTable = FROM_TABLE,
              expert_share: float | None | _FromTable = FROM_TABLE,
              architecture: str | None = None) -> MapResult:
    """the map text and metadata for one ftype.

    `inv` is the parsed inventory of that ftype's own dry run — for a virtual
    tier-L ftype, its base ftype's dry run — run with the class-A pins on the
    command line, so a shape-pinned tensor carries the heuristic's fallback type.
    An `_L` ftype is just another rung: tier L of its base type, its embeddings
    placed by the same share rule as every other rung. `model` and `imatrix` are
    recorded in the metadata only. `share` is the minimum share of body bytes
    held at the base type, None meaning the rung's (rung_of). `expert_notches` /
    `expert_share` are the expert cap's two knobs, each left unset meaning what
    EXPERT_CAP holds for the ftype; `expert_notches=0, expert_share=None` is the
    uncapped map. Production passes `share` and `expert_share` for a size whose
    request sets them and never `expert_notches`; the record's `share_overrides`
    names each of the two whose value in the map is not the default's. Shares that
    leave the text byte for byte what the defaults give return the default build,
    record and label included, unless `expert_notches` is given too.
    `architecture` is the model's GGUF `general.architecture`; the gate/up back
    fill (GATEUP_BACK_ARCHS) reads it, and None leaves the map as it was.
    """
    ft = ftype.lower()
    if ft not in FTYPES:
        raise LayoutError(f"unsupported ftype {ftype} (legacy/near-lossless types stay on the built-in "
                          f"heuristic): choose from {', '.join(FTYPES)}")
    table_notches, table_share = expert_cap_of(ft)
    shares_alone = isinstance(expert_notches, _FromTable)
    if isinstance(expert_notches, _FromTable):
        expert_notches = table_notches
    if isinstance(expert_share, _FromTable):
        expert_share = table_share
    if expert_notches < 0:
        raise LayoutError(f"expert_notches must be >= 0, got {expert_notches}")
    if expert_share is not None and not 0.0 < expert_share <= 1.0:
        raise LayoutError(f"expert_share must be in (0, 1], got {expert_share}")
    if share is not None and not 0.0 < share <= 1.0:
        raise LayoutError(f"share must be in (0, 1], got {share}")
    if prior is None:
        prior = load_prior()
    pr, kind_prior, r = prior.prior, prior.kind_prior, prior.r
    fam = FTYPES[ft][1]
    pin_res = [re.compile(p) for p in pins.patterns]
    given_inv = inv
    inv = annotate([dict(t) for t in inv], pin_res)
    inv_type = {t["name"]: t["type"] for t in inv}
    # class-B pattern -> the fallback type this ftype's dry run assigned, but for the
    # per-layer table's q4_0 in place of iq4_nl (table_type)
    shape_type = {}
    for p, name in pins.shape.items():
        ty = inv_type.get(name)
        if ty is None:
            raise LayoutError(f"{ft}: shape-pinned tensor {name} is missing from the dry-run inventory")
        if ty in SRC_TYPES:
            raise LayoutError(f"{ft}: shape-pinned tensor {name} was copied through as {ty} in the dry run — "
                              f"no quantized fallback to pin it to")
        shape_type[p] = table_type(ft, name, ty)
    pin_why = dict(pins.why)
    for p, name in pins.shape.items():
        pin_why[p] = f"{pin_why[p]} -> heuristic {inv_type[name]}"
        if shape_type[p] != inv_type[name]:
            pin_why[p] += f", {shape_type[p]} by the per-layer table rule"
    arch = classify(inv)
    base, default_share, embd_lo = rung_of(ft, arch)
    rung_share = default_share if share is None else share
    tied = not any(t["name"] == "output.weight" for t in inv)
    per_layer = any(t["name"] == "per_layer_token_embd.weight" for t in inv)
    if arch == "dense" and not per_layer:
        # a plain dense all-attention model is solved from the prior's own dense table: its
        # attention tensors are shaped unlike the pooled table's, whose per-tensor shares
        # would read as several times the per-byte sensitivity here. A per-layer-embedding
        # model (Gemma-E) classifies as dense too but is measured better on the pooled cells,
        # so it keeps layer-kind None
        for t in inv:
            if t["layer"] is not None:
                t["lk"] = "dense"
    bpw = bits_per_weight
    # every ftype is a share rung: the rung's base share of body bytes replaces the byte
    # budget entirely, and the body is solved for every model class
    recipe = "ident"
    body_layers = [t["layer"] for t in inv if t["layer"] is not None and t["quant"] and not t["pinned"]]
    if not body_layers:
        raise LayoutError(f"{ft}: no unpinned quantizable body tensor to solve — every block is "
                          f"pinned or the inventory has no body")
    n_layer = 1 + max(body_layers)

    # class-C tensor name -> its pin line's type, for the byte prediction
    fixed_names = {}
    for p, ty in pins.fixed.items():
        rx = re.compile(p)
        for t in inv:
            if rx.search(t["name"]):
                fixed_names[t["name"]] = ty
    # the embedding rule's inputs: each embedding-class tensor's share of the whole predicted
    # file (the heuristic's own inventory) and the type the target-based rule gives it
    file_bytes_heur = sum(t["bytes"] for t in inv) or 1
    target_rule = embd_rule(ft, tied)

    def rule_type(t):
        """the target-based rule's type; at >= Q5_K, where it has none, the heuristic's own."""
        if not target_rule:
            return t["type"]
        return target_rule["token_embd"] if t["kind"] == "per_layer_token_embd" else target_rule[t["kind"]]

    # the middle band's notch cap applies only at the Q4 rungs and above
    cap_ftype = ft.startswith(("q4_k", "iq4", "q5_k", "q6_k"))

    embd_choice, embd_shares = {}, {}
    for t in inv:
        if t["name"] in EMBD and t["quant"] and not t["pinned"]:
            file_share = t["bytes"] / file_bytes_heur
            # value per overall bit: a table that is a small share of the file is cheap
            # to keep at q8_0 (where the rung keeps any there), one that dominates it stays on
            # the target-based rule
            base_ty = rule_type(t)
            ty = "q8_0" if file_share <= embd_lo else (base_ty if file_share >= EMBD_HI else notch_up(base_ty))
            # at the Q4 rungs and above the middle band's notch is a ceiling, not a raise:
            # the tensor never gets more bits per weight than the heuristic's own type for it
            if (embd_lo < file_share < EMBD_HI and cap_ftype
                    and bits_per_weight(ty) > bits_per_weight(t["type"])):
                ty = t["type"]
            if ty not in NO_IMATRIX_OK:
                ty = "q4_k"
            embd_choice[t["name"]] = ty
            embd_shares[t["name"]] = {"share": round(file_share, 4), "type": ty}
    # a shape-incompatible embedding is pinned, not chosen by the rule; it is still an embedding
    # for the record's purposes, at the type its pin line carries
    embd_meta = dict(embd_choice)
    for p, name in pins.shape.items():
        if name in EMBD:
            embd_meta[name] = shape_type[p]

    fam_types = BODY_TYPES.get(ft, K_TYPES if fam == "k" else ALL_TYPES)
    if base not in fam_types:
        fam_types = fam_types + [base]
    fam_types = [ty for ty in fam_types if ty in r]
    # crushing below the base type (majority still >= 50 % at it): measured as a win on MoE and
    # per-layer-embedding models at IQ ftypes, a wash on hybrids, a loss on plain dense. K types
    # never crush; IQ4_NL keeps its floor so the file stays repackable.
    auto_crush = fam == "iq" and ft != "iq4_nl" and (arch == "moe" or per_layer)
    # bump-only (`ident`) unless the rule above applies
    weight_types = (fam_types if auto_crush
                    else [ty for ty in fam_types if bpw(ty) >= bpw(base) - 1e-9])
    # the expert cap (the ftype's EXPERT_CAP entry): on a `moe` body a solved routed expert's
    # candidates above the base type stop at the next `expert_notches` types up, the crush
    # candidates at or below it untouched
    expert_cap = arch == "moe"
    expert_types = weight_types
    if expert_cap and expert_notches:
        above = sorted((ty for ty in weight_types if bpw(ty) > bpw(base) + 1e-9), key=bpw)
        expert_types = ([ty for ty in weight_types if bpw(ty) <= bpw(base) + 1e-9]
                        + above[:expert_notches])

    items, info, sens, body_ref, embd_ref, body_params = [], {}, {}, 0, 0, 0
    expert_names = set()
    for t in inv:
        if not t["quant"] or t["pinned"]:
            continue
        name = t["name"]
        if name in EMBD:
            ty = embd_choice[name]
            items.append((name, [(ty, 0.0, tensor_bytes(ty, t["ne0"], t["rows"]))]))
            embd_ref += t["bytes"]
        elif t["layer"] is not None:
            body_ref += t["bytes"]
            body_params += t["ne0"] * t["rows"]
            is_expert = bool(EXPERT_KIND.match(t["kind"]))
            if is_expert:
                expert_names.add(name)
            cands = expert_types if (expert_cap and is_expert) else weight_types
            s = prior_value(pr, kind_prior, t, n_layer)
            sens[name] = s
            opts = [(ty, s * r[ty], tensor_bytes(ty, t["ne0"], t["rows"])) for ty in cands]
            opts.sort(key=lambda o: o[2])
            items.append((name, opts))
        info[name] = t
    crush_pass_bytes = None
    frac = rung_share
    # the expert cap's share: a second constraint over the solved routed experts alone, carried
    # by both passes of the solve
    sub = ((expert_names, expert_share)
           if (expert_cap and expert_share is not None and expert_names) else None)
    # a share rung has no byte target at all: the share cap alone defines it
    budget = float("inf")
    if auto_crush:
        # the IQ crush pass has no heuristic budget to be neutral against: pass 1 solves
        # bump-only at the rung's share, pass 2 re-solves at those bytes with the crush
        # candidates allowed, so a crush only ever funds a bump
        bump_items = [(name, opts if name in EMBD
                       else [o for o in opts if bpw(o[0]) >= bpw(base) - 1e-9] or opts)
                      for name, opts in items]
        pass1 = solve_majority(bump_items, budget, base, frac, sub=sub)
        crush_pass_bytes = sum(next(o[2] for o in opts if o[0] == pass1[name])
                               for name, opts in bump_items)
        budget = crush_pass_bytes
    choice = solve_majority(items, budget, base, frac, sub=sub)
    # the gate/up back fill, after the last solve: it moves only the solved gate and up
    # routed experts and never adds bytes
    back = None
    if gateup_back_applies(ft, arch, architecture):
        back = gateup_back(choice, {name: info[name] for name, _ in items
                                    if name not in EMBD and GATEUP_BACK_KIND.match(info[name]["kind"])},
                           base)
        if back:
            # a lifted tensor's candidate list may stop below the lift (a cap a caller asked
            # for): its option is added so every byte sum below reads the type it carries
            for name, opts in items:
                if choice[name] == back["type"] and not any(o[0] == back["type"] for o in opts):
                    t = info[name]
                    opts.append((back["type"], sens[name] * r.get(back["type"], 0.0),
                                 tensor_bytes(back["type"], t["ne0"], t["rows"])))
    # the hyper-connection rule, after the last solve and the back fill: each of its tensors
    # carries a bf16 line, whatever placed it; nothing else moves
    hc = hc_bf16_names(ft, inv, pins.mtp_blocks, fixed_names)
    hc_set = set(hc)
    hc_solved = {name for name, _ in items if name in hc_set}
    for name, opts in items:
        if name in hc_solved:
            choice[name] = HC_BF16_TYPE
            t = info[name]
            opts.append((HC_BF16_TYPE, 0.0, tensor_bytes(HC_BF16_TYPE, t["ne0"], t["rows"])))
    # the dense Q4_K_M rule, over the finished solve: the solve ran with every kind in it, so
    # a line the rule does not name is the one it would have been without the rule
    dense = dense_rule(ft, arch, inv_type)
    dense_kinds = fixed_kinds(inv, info) if dense == DENSE_FIXED else None
    if dense == DENSE_FIXED and not dense_kinds:
        dense = dense_kinds = None
    for name, opts in items:
        if dense == CONV_HEURISTIC:
            ty = inv_type[name]
            if name in EMBD:
                embd_choice[name] = embd_meta[name] = embd_shares[name]["type"] = ty
        elif dense == DENSE_FIXED and name not in EMBD:
            ty = DENSE_FIXED_TYPES.get(info[name]["kind"], choice[name])
        else:
            continue
        choice[name] = ty
        if not any(o[0] == ty for o in opts):
            opts.append((ty, 0.0, tensor_bytes(ty, info[name]["ne0"], info[name]["rows"])))
    pred = sum(next(o[2] for o in opts if o[0] == choice[name]) for name, opts in items)
    heur = body_ref + embd_ref

    # A -> q4_0 for a whole block the MTP detection named, the ftype's imatrix-free floor for
    # any other one; B -> the ftype's own fallback; C -> f32; a hyper-connection tensor's own
    # line -> bf16, and one inside a whole-block pin gets a line of its own before the block's
    class_a_type = dict(pins.class_a_types(ft))
    hc_line = {"^" + name.replace(".", "\\.") + "$": name for name in hc}
    hc_by_block = defaultdict(list)
    for name in hc:
        if name not in hc_solved:
            hc_by_block[int(name.split(".")[1])].append(name)
    lines = []
    for p in pins.patterns:
        b = block_id(p)
        if b is not None:
            lines += ["^" + name.replace(".", "\\.") + "$=" + HC_BF16_TYPE for name in hc_by_block[b]]
        lines.append(f"{p}=" + (HC_BF16_TYPE if p in hc_line
                                else shape_type.get(p) or pins.fixed.get(p) or class_a_type[p]))
    for name in sorted(embd_choice, key=natural):
        lines.append("^" + name.replace(".", "\\.") + "$=" + embd_choice[name])
    body_lines = [("^" + name.replace(".", "\\.") + "$=" + choice[name]) for name, _ in items if name not in EMBD]
    lines += sorted(body_lines, key=natural)
    hist = defaultdict(lambda: defaultdict(int))
    for name, _ in items:
        if name not in EMBD:
            hist[info[name]["kind"]][choice[name]] += 1
    base_share = 0.0
    # the body's shares and bitrate are over the whole solved body, a hyper-connection tensor
    # at its bf16 line and so off the base type
    bb = [(name, next(o[2] for o in opts if o[0] == choice[name]), choice[name]) for name, opts in items if name not in EMBD]
    if bb:
        base_share = sum(b for _, b, ty in bb if ty == base) / sum(b for _, b, _ in bb)
    body_bytes = sum(b for _, b, _ in bb)
    # the solved routed experts' own base share, measured as body_base_share measures the body
    expert_base_share = None
    if arch == "moe" and expert_names:
        eb = [(b, ty) for name, b, ty in bb if name in expert_names]
        eb_tot = sum(b for b, _ in eb)
        if eb_tot:
            expert_base_share = round(sum(b for b, ty in eb if ty == base) / eb_tot, 3)
    # the whole file at the types this map produces: solved tensors at their choice, pinned
    # ones at their pin line's type, everything else (f32 norms, copied-through) unchanged
    chosen_bytes = {name: next(o[2] for o in opts if o[0] == choice[name]) for name, opts in items}
    pin_type = {pins.shape[p]: shape_type[p] for p in pins.patterns if p in pins.shape}
    pin_type.update(fixed_names)
    for p, ty in class_a_type.items():
        rx = re.compile(p)
        for t in inv:
            if t["quant"] and rx.search(t["name"]):
                # a shape-pinned tensor inside a class-A block: llama-quantize applies the
                # block line (the first matching pattern wins, and the block lines come
                # first) and demotes its type through the fallback table for a tensor that
                # is not 256-wide — which is what the ftype's dry run, run with that block
                # pin, recorded and the shape line repeats. So the shape line's type is
                # what the file carries. A tiny (class-C) pin never sits in a pinned block.
                pin_type.setdefault(t["name"], ty)
    # a pinned hyper-connection tensor is at its bf16 line, which comes before any other
    pin_type.update({name: HC_BF16_TYPE for name in hc if name not in hc_solved})
    file_bytes_pred, total_params = 0, 0
    for t in inv:
        total_params += t["ne0"] * t["rows"]
        if t["name"] in chosen_bytes:
            file_bytes_pred += chosen_bytes[t["name"]]
        elif t["pinned"] and t["quant"]:
            file_bytes_pred += tensor_bytes(pin_type.get(t["name"], "q8_0"), t["ne0"], t["rows"])
        else:
            file_bytes_pred += t["bytes"]
    # the knobs this map was built with: the cap acts only on a `moe` body with a solved routed
    # expert, and anywhere else the map is the uncapped one and says so, whatever was asked
    if not (expert_cap and expert_names):
        expert_notches, expert_share = EXPERT_OFF
        table_share = None
    # the shares this map was built with that are not the defaults for its ftype and body: a
    # share asked for at its default, or an expert share where the cap does not act, is none
    share_overrides = {
        knob: {"default": default, "used": used}
        for knob, default, used in (("share", default_share, rung_share),
                                    ("expert_share", table_share, expert_share))
        if used != default
    } or None
    text = "\n".join(lines) + "\n"
    if share_overrides and shares_alone:
        # a map that comes out as the one the defaults give is that map, whatever shares were
        # asked: its record is the default build's whole, so nothing reads a default file as
        # hand-set. A caller that sets the notches too is asking about the knobs themselves
        # and gets the record of what it asked
        plain = build_map(ft, given_inv, pins, prior=prior, model=model, imatrix=imatrix,
                          architecture=architecture)
        if plain.text == text:
            return plain
    # X<N> / x<F> carry the knobs applied, as the research label does; B<N> marks a map the
    # gate/up back fill changed, N its lifted layers, so it never reads as a plain share rung;
    # a body the dense Q4_K_M rule typed is labelled with the rule's own name
    variant = dense or (f"shr{share_label(rung_share)}"
                        + (f"X{expert_notches}" if expert_notches else "")
                        + (f"x{share_label(expert_share)}" if expert_share is not None else "")
                        + (f"B{len(back['layers'])}" if back else "")
                        + ("+crush" if auto_crush else ""))
    meta = {"model": model, "imatrix": imatrix, "ftype": ft.upper(), "base_type": base, "family": fam,
            "recipe": recipe + ("+crush" if auto_crush else ""),
            "variant": variant,
            "auto_crush": bool(auto_crush),
            "rung_mode": "share", "tier": tier_of(ft),
            "rung_share": rung_share, "crush_pass_bytes": crush_pass_bytes,
            "embd_shares": embd_shares,
            "arch": arch, "tied": tied, "n_layer": n_layer, "body_rule": True,
            "pins": {p: pin_why[p] for p in pins.patterns},
            "shape_pins": {pins.shape[p]: shape_type[p] for p in pins.patterns if p in pins.shape},
            "fixed_pins": {name: fixed_names[name] for name in sorted(fixed_names, key=natural)},
            "embeddings": embd_meta,
            "bytes": {"heuristic_body+embd": heur, "map_body+embd": pred, "ratio": round(pred / heur, 4) if heur else None,
                      "note": "quantizable, unpinned tensors only; pinned/unquantized tensors are identical in both"
                              + (HC_PINNED_NOTE if len(hc_solved) < len(hc) else "")},
            "expert_notches": expert_notches, "expert_share": expert_share,
            "expert_base_share": expert_base_share,
            # None on the map the default shares give; rung_share and expert_share above
            # are the shares used either way
            "share_overrides": share_overrides,
            # the architecture the caller gave, and the back fill's record when it changed the
            # map: then the body's base share is measured off the final map and is no longer
            # held at rung_share, the share the solve was given — below it on every measured map
            "gguf_arch": architecture,
            "gateup_back": back,
            # the hyper-connection tensors at bf16; a solved one is in the body's shares and
            # bitrate below at bf16, off the base type, and the heuristic's bitrate is its own
            "hc_bf16": {name: HC_BF16_TYPE for name in sorted(hc, key=natural)},
            # how many of them the solve placed, and so are in the body figures; the rest
            # are pinned and in none of them
            "hc_bf16_in_body": len(hc_solved),
            # the dense Q4_K_M rule that typed the body (DENSE_FIXED or CONV_HEURISTIC), None
            # for a body the rung's share made: under it the base share below is measured off
            # the final map and is not held at rung_share
            "dense_rule": dense,
            # what DENSE_FIXED typed (fixed_kinds), None under anything else
            "dense_kinds": dense_kinds,
            "body_base_share": round(base_share, 3) if bb else None,
            "body_bpw": round(8.0 * body_bytes / body_params, 3) if (bb and body_params) else None,
            "body_bpw_heuristic": round(8.0 * body_ref / body_params, 3) if body_params else None,
            "total_params": total_params, "file_bytes_pred": file_bytes_pred,
            "file_bpw_pred": round(8.0 * file_bytes_pred / total_params, 3) if total_params else None,
            "histogram": {k: dict(sorted(v.items(), key=lambda x: -x[1])) for k, v in sorted(hist.items())},
            "prior": PRIOR_NAME, "pin_rule": "floor", "embd_cap": "heur", "generator": GENERATOR,
            "generator_key": generator_key()}
    return MapResult(lines=lines, text=text, info=meta, variant=variant)
