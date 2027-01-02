# Per-tensor layout maps for llama.cpp quants

A layout map is a llama-quantize `--tensor-type-file`: one `^tensor$=type` line per
quantizable tensor, so a quant of a given ftype places its bits per tensor instead of
following llama-quantize's built-in per-name heuristic. The maps shipped in the
`layouts/` folder of a GGUF release are produced by exactly the code in this repo.

This repo is an export from the (currently private) service that builds and uploads
those releases. It is a snapshot per generator key, not a development repo: each commit
is one state of the generator, tagged `key-<generator key>`, which is the key every
release's `layout.json` records. Issues are welcome; changes land in the service repo
first and arrive here as the next snapshot.

## What's here

`layout/`, the generator package, stdlib only, with no container and no network:

- `dryrun.py`: the `llama-quantize --dry-run` argv and its output parser, which also
  reads the model's `general.architecture` out of the same output
- `generate.py`: pins, the embedding rule, the body solve, the gate/up back fill, the bf16
  hyper-connection lines, the dense `Q4_K_M` rule, the map text and metadata
- `solver.py`: the type search under a base-share floor and the block/type tables
- `shape.py`: a body-shape key over a model's tensor list
- `prior.json`: the frozen cross-model prior the solve is calibrated on

`llama.cpp/llama-quant.cpp`, the override the CPU image is built with: at the pinned
llama.cpp tag, `src/llama-quant.cpp` is replaced by this file before the build. It
matters for reproduction because the dry runs and the quantize itself run against that
binary, and because the shape pins (any weight whose first dimension is not a multiple of
256) take their type from that binary's own heuristic, so the map is byte-neutral there.

## The prior

`prior.json` is frozen: it is written by the measurement campaign's rebuild, from the
measurements it was fit on plus the named, separately measured cells that rebuild carries (one
today, `dense|attn_gate`), and a cell is never edited into the file alone. Any change to it
changes the generator key. It has three parts:

- `prior`, the sensitivity cells, keyed `context|kind|band`. The context is `attn`,
  `gdn`, `dense` or `-` (the pooled cells), the kind is the tensor's role
  (`attn_q`, `attn_k`, `attn_v`, `attn_qkv`, `attn_gate`, `attn_output`, `ffn_up`,
  `ffn_gate`, `ffn_down`, `ssm_alpha`, `ssm_beta`, `ssm_out`), and the band is where the
  tensor's block sits in the model: `first`, `early`, `mid`, `late`, `last`. A cell's
  value is that group's measured share of the damage.
- `kind_prior`, the same values pooled over the bands, used as the fallback when a cell
  is missing.
- `r`, the damage of each quantization type relative to `q2_k`, which is `1.0`:
  for example `q3_k` 0.3227, `q4_k` 0.0551, `q5_k` 0.0178, `q6_k` 0.0079, and `q8_0`,
  `f16` and `f32` are `0.0`. The solve spends bits by damage per byte, `r` against
  the cell.

The cells were fit from degrade-one measurements on Qwen3.5-0.8B and 4B, with the
`dense` cells fit from granite-3b and granite-8b. The exception is `dense|attn_gate`, a
`kind_prior` cell only: neither granite has an attention gate, so it is set to the
`dense|attn_q` value and was measured with that value on Muse-Glimmer-1.5-30B.

## How a map is built

The service does this per quant:

1. `dryrun.dry_run_args("q8_0", src, out, None, [], threads)`, run in the image, then
   `dryrun.parse_inventory(text)`: the q8_0 inventory, every tensor with its shape,
   source type and byte count.
2. `generate.covered_names(<the imatrix GGUF's tensor names>)`: which tensors the
   imatrix has data for.
3. `generate.find_pins(inv_q8, covered, mtp_blocks=<the model's MTP block ids>)`: the
   pins, being tensors the imatrix does not cover, tensors whose first dimension is not a
   multiple of 256, and tiny body tensors. Pins are the first lines of the map, because
   in llama-quantize the first matching rule wins.
4. `dryrun.dry_run_args(<the llama-quantize ftype>, src, out, imatrix,
   pins.class_a_types(<the rung ftype>), threads)`, run in the image, then
   `parse_inventory` again: the ftype's own inventory, which is what the heuristic
   would have produced.
5. `generate.build_map(<the rung ftype, lower case>, inv, pins, model=..., imatrix=...,
   architecture=dryrun.parse_architecture(<the q8_0 dry run's text>))`. The architecture
   is the one the q8_0 dry run of step 1 prints; leaving it out builds a different map
   wherever the gate/up back fill applies (below). `result.text` is the map, written as
   `<file>.tensor-types.txt`; `result.info` is the record written as
   `<file>.layout.json`, including `generator_key`, `quantize_ftype`,
   `llama_cpp_version` and `gguf_arch`, the architecture the map was built with.
   A record whose `share_overrides` is not null is of a map that shares other than the
   defaults changed, and where `share` is listed its `rung_share` is the share it was
   solved for, not the rung's own: pass each listed `used` value as the keyword of the same name (`share` is
   the body's minimum share at the base type, `expert_share` the routed experts') to
   get that map again.
6. The quantize run:

```
./llama-quantize --imatrix <imatrix.gguf> \
    [--tensor-type 'blk[.]<N>[.]=q4_0' once per MTP block N] \
    --tensor-type-file <map.tensor-types.txt> \
    <src.gguf> <dst.gguf> <FTYPE> <threads>
```

The bracketed line is conditional: the `blk[.]N[.]` pins appear only for models that
have MTP or NextN blocks. A gpt-oss model never gets a map — its FFN tensors stay in
mxfp4 — so no mapped file of one exists.

The rung and the ftype are not always the same name. A rung is a minimum share of body
bytes held at the base type, and three rungs have no llama-quantize ftype of their own:
`Q4_K_L` is quantized as `Q4_K_M`, and `Q6_K_L` and `Q6_K_S` as `Q6_K`, while the map is
solved for the named rung. Every other rung uses its own name.

One rung depends on the model: on a mixture-of-experts model `IQ2_S` is base type `iq2_s`
with 87 % of the body bytes held at it, where on every other model it is `iq2_xs` with
70 %. There no embedding table is kept at `q8_0` for being small, as every other rung keeps
one at or under 3 % of the file: it goes one step above the type the embedding rule gives it
(`token_embd` at `q3_k` and `output` at `q5_k` when the two are separate). `MOE_RUNGS` in
`generate.py` holds it.

`rung_share` in the record is the share the solve was given: the rung's, or the one set in
its place (`share_overrides`, step 5). Three kinds of map may not hold it: `IQ2_M` and `IQ2_S` on a mixture-of-experts
model whose architecture is `qwen35moe` or `qwen4exp`; `Q5_K_M`, `Q6_K_S`, `Q6_K` and
`Q6_K_L` on a model with the hyper-connection mixers described below; and `Q4_K_M` on a dense
model, also below. At `IQ2_M` and `IQ2_S` a pass over the finished solve, the
gate/up back fill, takes the bytes the solve put above the base type on the routed
`ffn_gate_exps` / `ffn_up_exps`, sets those tensors to the base type and re-spends the
bytes one IQ type up (`iq2_s` to `iq3_xxs`), a layer's gate and up together, from the
last layer backwards, stopping at the first layer that does not fit, so the file never
grows. The record says so: `gateup_back` holds the lift type, the budget, the bytes spent
and the lifted layers, `body_base_share` and `expert_base_share` are measured off the
final map and not held at `rung_share`, which stays the share the solve was given (below it on every
map the rule was measured with: `IQ2_M` 0.631 on Qwen4-35B-A3B and 0.615 on Qwen3.6-35B-A3B,
`IQ2_S` 0.841 on the latter), and the `variant` label carries `B<N>` for N lifted layers. Every other map
carries `gateup_back` as null.

At `Q5_K_M`, `Q6_K_S`, `Q6_K` and `Q6_K_L` the hyper-connection mixers of a `qwen4exp`
model are kept at bf16: every quantizable `blk.N.<kind>.weight` whose kind is
`hc_attn_up`, `hc_ffn_up`, `hc_attn_down_inject`, `hc_ffn_down_inject`, `hc_attn_down`
or `hc_ffn_down`, outside the MTP blocks, carries a `bf16` line instead of the type the
map gave it — the rule is keyed on those kinds, not on the architecture. The solve runs
with them in it, so every other line is what it would have been; an MTP block's mixers
keep the block's `q4_0` line, which comes first. The record lists them under `hc_bf16`,
counts them at bf16 in `file_bytes_pred`, and measures `body_base_share` and `body_bpw`
over the whole solved body as before — those of these tensors the solve placed at bf16 and
so off the base type (`hc_bf16_in_body` counts them), a pinned one (a shape pin or a tensor
without imatrix data) in neither figure, as no pinned tensor is; `body_bpw_heuristic` stays
the heuristic's own file. The solve still holds `rung_share` with these tensors at the
types it gave them; counted at bf16 the recorded
`body_base_share` can read under `rung_share` (on Qwen4-35B-A3B: `Q6_K_S` 0.894 against
0.90, and `Q6_K_L` 0.49957, recorded as 0.5, against 0.50). Every other map carries
`hc_bf16` as `{}`.

At `Q4_K_M` a dense model (no mixture of experts, no `ssm_*` tensors) without a per-layer
embedding table is typed by rule, over the finished solve. There are two rules, and
`dense_rule` in the record names the one that made the map, as the `variant` label does:

- `dense-by-kind`: every `ffn_down`, `attn_output`, `attn_k` and `attn_v` the solve placed
  goes to `q5_k`, and every `ffn_up`, `ffn_gate` and `attn_q` to `q4_k`. The kinds are matched
  by their whole name, so a fused `attn_qkv` is not one of them; any other tensor keeps the
  type the solve or the embedding rule gave it. `dense_kinds` lists the kinds the rule typed,
  each with its `type`, how many `tensors` carry it by the rule and how many `other` tensors
  of the kind do not. A model where the rule types nothing keeps the solved map.
- `conv-heuristic`, on a model with `blk.N.shortconv.*` tensors: every tensor that is not
  pinned, the embeddings included, carries the type the `Q4_K_M` dry run gave it, which is the
  type the built-in heuristic picks. `dense_kinds` is null here.

Pinned tensors keep their pin under both. `rung_share` stays the share the solve was
given (0.70 unless another was set and changed the map), and `body_base_share` and
`body_bpw` are measured off the final map: 0.545, 0.583 and 0.56 on the three models
`dense-by-kind` was measured with. Every other map carries `dense_rule` and `dense_kinds` as
null. `DENSE_FIXED_TYPES` in `generate.py` holds the types.

The `--tensor-type-file` goes last on the command line, after any `--tensor-type`, so
those earlier rules win where they overlap. There are no
`--output-tensor-type` or `--token-embedding-type` flags under a map: the map places the
embedding tensors itself.

## Recreating a released file

A mapped release ships `layouts/<file>.tensor-types.txt` and `layouts/<file>.layout.json`
next to the GGUF, and the release README links them.

1. Read `layouts/<file>.layout.json`: it names the `generator_key` and the
   `llama_cpp_version` the file was built with.
2. Check out the tag `key-<generator_key>` in this repo. That is the exact prior and the
   exact rules the map came from.
3. Build llama.cpp at the tag in `llama_cpp_version`, with this repo's
   `llama.cpp/llama-quant.cpp` copied over its `src/llama-quant.cpp`.
4. The released `.tensor-types.txt` is the map, so running the quantize command line
   above with the release's imatrix and the release's source GGUF reproduces the file.
   To check the map itself as well, rerun steps 1 to 5 above against the same source and
   imatrix and diff the result against the released map: it should be identical.

## This export

Generator key: c70561cb454a2280

The method write-up is linked from every release's README.
