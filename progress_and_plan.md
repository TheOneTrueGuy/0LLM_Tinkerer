# Progress and Plan

## Recent Developments
- Integrated circuit-tracer minimal plan for model circuit analysis and visualization.
- Added Weight Inversion Tinker feature (invert all or part of model weights, with UI and safety features).
- Implemented dynamic layer pattern detection for layer range operations (works for GPT-2, Llama, BERT, etc.).
- Added a general Weight Editing tab in Gradio:
  - Select layer/module and parameter (weight, bias, etc.)
  - View stats and preview values
  - Set, scale, or randomize all values
  - Direct matrix editing for small parameters
  - Restore original weights at any time
- Added a **RunPod Tinker** tab:
  - Deploy or connect to a RunPod GPU pod via GraphQL API
  - Base64-embedded dockerArgs deployment (no SSH/SCP required)
  - Remote model loading, generation, weight inversion, and restore
  - List available GPUs, check pod health, and terminate pods
  - Reconnect to an existing pod by ID or proxy URL
  - Pre-fill API key from `RUNPOD_API_KEY`, `.env`, or `runpod_api_key.txt`
- Unified `WeightInverter` into `weight_inversion_implementation.py` (imported by `app.py` and the RunPod handler)
- Prompt/output history panel reads `outputs.jsonl`
- Circuit Tracer tab wraps `circuit_tracer_demo.py`
- Weight Inversion tab: paired generate (original vs modified) and live original/modified view toggle
- Model Architecture tab: clickable Plotly graph, multi-select nodes, descendant parameter list, batch set/scale/random
- All features are model-agnostic and support major HuggingFace transformer models.
- Added **Layer Surgery** tab (`layer_surgery.py`, `LayerSurgeon`):
  - Detects the repeating decoder block ModuleList (GPT-2 `transformer.h`, Llama `model.layers`, ...)
  - Insert a deepcopied block at any position; init modes: copy source weights,
    copy+noise (gaussian jitter at N% of each tensor's std), identity (zero out-projections), random
  - Move a block to a new index (reorder the stack); jitter a block's weights in place
  - Remove a block (with confirm; refuses to remove the last one)
  - Insert a submodule (e.g. `mlp`) as a standalone residual layer via `ResidualWrap`
    (`y = x + inner(x)`; filters block-level kwargs, matches tuple-vs-tensor return convention
    detected by a forward-hook probe)
  - Same-model graft at any granularity: whole block, `mlp`, `attn`, single tensor
    (`copy_module_weights`, strict `load_state_dict`)
  - Fixes `layer_idx` attributes and syncs the config depth attr (`num_hidden_layers`/`n_layer`/...)
  - Structural ops rebase the `WeightInverter` backup (param names shift on insert/remove)
- Added **Neuron Explorer** tab (`neuron_explorer.py`, `NeuronExplorer`) —
  the steering-first method from lyramakesmusic/neuron-explorer, model-agnostic:
  - Discovers the decoder block stack and each block's down-projection by shape
    (handles nn.Linear and Conv1D), so steering works on any loaded causal LM
  - `Steer`: −/0/+ rollouts for one neuron; hooks run on the live model, so they
    compose with inversion, edits, and surgery (reuses the surgeon's cached
    block stack so positions stay correct after inserts)
  - `Sweep`: neurons (`all`/`random:N`/`a-b`/`a,b,c`) × prompts × doses, plus
    per-prompt baselines and random-direction controls, appended incrementally
    to `neuron_runs/<name>.jsonl`; `rel`/`abs` dose units
  - `Browse`: word-shift score per unit vs controls percentile; click a row for
    its rollouts
  - `Fires`: token-level activation shading / top-firing neurons
  - RunPod: `runpod_handler.py` gained `/neuron_info`, `/neuron_steer_generate`,
    and a background-thread `/neuron_sweep` + status/result endpoints;
    `neuron_explorer.py` is shipped to pods via dockerArgs alongside the handler
  - Smoke-tested on gpt2 (CPU): steer, 22-rollout mini sweep, ranking, fires,
    post-surgery position shifts
  - `Sculpt` (`NeuronSculptor`): steering findings -> persistent weight edits.
    scale/ablate write column, bias push (exact hook equivalents, verified
    bit-identical greedy decode), scale read rows (approximate). Undoable op
    log storing original tensor slices; transient-vs-edited compare generate.
    Browse row click fills Steer layer+neuron. Note: bias push needs a
    down-proj bias (GPT-2 yes, Llama no).
- Added `interface.load`/`refresh_ui_state` + `_loaded_model_updates()`:
  page load now reflects the server-side model in every browser session
  (previously widgets only populated in the session that clicked Load).
  Verified end-to-end via gradio_client on the live app: load, steer, fires,
  22-rollout sweep, browse ranking, sculpt apply/compare/undo.

### Env notes (learned 2026-11-04)

- **venv is not relocatable**: the project moved OneDrive\Desktop -> Desktop;
  `venv\Scripts\*.exe` launchers keep the old python path baked in and fail.
  `python -m pip` works; recreate the venv or force-reinstall owning packages
  to regenerate launchers.
- **circuit-tracer is isolated in `circuit_venv/`**: it pins transformers<5 +
  huggingface-hub<1.0, which conflict with main venv (tf 5.15 + gradio needs
  hub>=1.16). `circuit_tracer_demo.py` resolves the CLI via
  `CIRCUIT_TRACER_EXE` -> `circuit_venv` -> PATH. Don't install
  circuit-tracer into `venv`.

### Gradio session-state gotchas (learned 2026-11-03)

- `gr.update(choices=...)` persists only into **per-session** component state.
  Browser sessions (websocket) keep it; stateless API calls do not — a
  dropdown updated in one session validates `choices=[]` in another.
- Neuron Explorer dropdowns use `allow_custom_value=True` as a safety net.
  Older tabs' dropdowns (layer_selector, layer_dropdown, param_dropdown,
  graft/insub selectors, arch_nodes CheckboxGroup) still rely on session
  state — fine in-browser, but API calls that skip the load step get
  "not in the list of choices". Normalize if the API becomes a real path.
- CheckboxGroup validates choices too and has no allow_custom_value escape.
- gradio_client sends session_hash, so same-`Client` sequences DO share
  session state — useful for testing.

## DONE: session/ops persistence v1 (2026-11-06)

- `session_store.py`: `sessions/<name>.json` (model, safetensors, gen params,
  config fingerprint) + `sessions/<name>.ops.jsonl` (ordered op specs)
- `NeuronSculptor`: every op records a serializable `spec` (bias_push stores
  resolved abs magnitude so replay needs no calib prompts); `serialize_ops()`
  + `replay_ops()` — replay verified bit-identical weights+outputs on gpt2
- Session tab: Save session / Load fields only / Reload model + replay ops
  (fingerprint mismatch warns). `last` autosaved on model load and on every
  sculpt apply/undo.
- Deferred: surgery op serialization, full patch-stack unification
  (inversion/weight-edit/arch-graph ops into the same spec stream), runpod
  session fields.

### Original plan (reference)

Goal: state survives restarts and session boundaries. This doubles as the
forcing function for the patch stack / marshals (ops become serializable data).

### Design decisions (agreed)

- Persist **op specs**, not tensor state: `{kind, layer, neuron, factor,
  dose, dose_mode, ts}` per op; re-derive backups on replay. Same for
  inversion config and weight-edit params.
- **Replay, don't snapshot** — op replay is transparent, reorderable, and
  becomes the marshals system. "Save Model" stays the snapshot escape hatch.
- Files: `sessions/<name>.json` (model name, safetensors, gen params, UI
  fields) + `sessions/<name>.ops.jsonl` (ordered op list). JSON only, never
  pickle.
- Model identity guard: store model name + config fingerprint; warn/refuse
  replay on mismatch.
- Startup UX: restore fields immediately; model reload via explicit
  "Reload last model" button (load is the expensive part), then replay ops.

### Pitfalls to handle

- **Replay order + index drift**: "layer 5" shifts meaning after surgery
  insert. Prefer module *names* over indices where possible; surgery op
  serialization deferred from v1 anyway.
- **Partial replay**: op N of M fails (shape changed) -> decide
  stop-and-report vs apply-what-you-can. Default: stop, report, offer skip.
- NeuronSculptor already keeps backups in `op["backups"]`; needs a parallel
  `spec` dict for serialization + a `replay(spec)` path.
- Restore should run on a clean model: restore/undo any existing ops first.

### v1 scope

1. `sessions/` save/load for model name + params + UI fields
2. Serializable op specs for NeuronSculptor ops (sculpt, later inversion)
3. "Reload last model" + "Replay ops" + autosave-on-change (or explicit Save)
4. Defer: surgery op serialization, weight-edit/arch-graph op unification
   (the full patch-stack consolidation), runpod session fields

### Also queued: sharing/packaging

- `setup.bat`/`setup.ps1` — venv + pip install + launch in ~30 lines; the
  cheap way for friends to try the repo (do soon)
- Later options: portable embeddable-python zip (~1-2GB, dead reliable);
  Docker image; true exe (Nuitka > PyInstaller for ML apps, ~1.5-3GB,
  finicky hidden imports — defer until the UI stack settles, Gradio vs
  Flask changes bundling). circuit_venv stays external regardless; model
  weights still download on first run.

### Quick test items still open

- Layer Inspection + arch graph click-through in browser (backend verified
  via API; UI path was untested until the page-load fix)
- A real `random:64` sweep in browser to watch progress UX
- Fires token shading render in browser

## Design direction: Weight-Space Programming & Weight-Space Modelling (WSP/WSL)

Two related research directions, added 2026-11-04:

### Weight-Space Programming (WSP)

Source: Takehi, Teoh, Zhang, Khattab — "Sparks of Weight-Space Programming"
(rikiyat.github.io/blog/weight-space-programming; logs: RikiyaT/lm_understand-logs).
A frontier LLM reads and writes raw weights directly from a natural-language
spec — no gradients, no training loop. Read what a net was trained to do from
weights alone; wrote game-playing nets beating 100M-step PPO policies; fixed
Qwen3.5-0.8B reasoning loops editing 0.016% of weights (MATH-500 7.9%->48.1%).
Known limit per the paper: edits can remove a fault that hides an ability but
couldn't add an ability the model lacked.

**Not frontier-gated**: replications exist on open-weight models — Qwen 3.8
27B on a laptop (Simon Willison), GLM-3.5-flash + another Qwen per a second
experimenter. Capability is a threshold, not a moat: recent open models read
and interpret weights well enough for the near-term WSP loop. The heavy
results (writing nets from scratch) likely still scale with capability, so a
hosted-or-modest-local agent driving tinker ops on a small target model is
the realistic v1.

**Tinkerer fit**: the app is already the manual version — humans read weights
(Layer Inspection, arch graph, Neuron Explorer fires) and write them (Weight
Editing, inversion, Sculpt). WSP = put an LLM in the loop driving the same
tools. This is exactly the planned **MCP server** + an agent harness:

- Tools to expose: list layers/modules, weight stats + value preview,
  apply op (sculpt/invert/edit), paired generate, sweep/browse queries
- The serializable-op work (persistence slice) gives ops as data — the same
  schema an agent should emit and the op log records
- Eval loop: agent edits -> paired generate / benchmark prompt -> keep or
  restore. Reuses the op log + paired generate already built

### Weight-Space Modelling / Weight Space Learning (WSL)

Source: Damian Borth, Weight Symmetries Workshop keynote, ICML 2026
(ICML-Weight_Space_Learning-Keynote.pdf in repo). Treats weights as a data
modality: learn representations of weights/biases for downstream tasks.
Taxonomy: weight statistics, transformer autoencoders over weights,
equivariant/graph nets over parameters, INR/RNN decoders, weight-space
diffusion generation. "Editing weights today is pixel space; WSL is the
latent space."

**Tinkerer fit** — upgrade broadcast "pixel" ops (set/scale/random on whole
tensors) into latent ops, staged by effort:

1. **Checkpoint / task-vector arithmetic** (cheap v1): W1 + λ·(W2 − W0)
   merge, model soup, negation. Needs cross-checkpoint loading — already a
   deferred layer-surgery idea; promotes it up the queue
2. **Latent basis on weight ensembles**: PCA on families of weights —
   sweep deltas, inversion snapshots, LoRA collections, marshal variants —
   gives drift directions / "concept axes" in weight space; visualize like
   the explorer's neuron embeddings (already have `writes` layout doing
   neuron-level similarity placement)
3. **Latent-space speculative ops**: run the planned GA/CA/annealing in the
   low-dim latent instead of raw weight space — the dimensionality reduction
   that makes those ideas viable
4. **Aspirational**: autoencoder/diffusion over weight patches for weight
   synthesis (needs model zoos / ensembles to train on — RunPod job)

## Queue order (agreed 2026-11-07)

1. **Latent basis over weight ensembles** — PCA on task-vector deltas from
   merges/sweeps/marshal variants; visualize like neuron embeddings
2. **Agent tool surface + OpenRouter adapter** — DONE v1 (wsp_agent.py): tools = model_info/list_layers/weight_stats/generate/sculpt_op/undo; streaming loop; WSP Agent tab. Verified live qwen3-32b on gpt2. NEXT: richer tools (merge, sweep, weight_matrix inspect/edit, session ops), agent-run persistence — env-var key (RunPod-style),
   OpenAI-compatible calls to Qwen3.5/GLM-4.5-flash etc.; tools = list_layers,
   weight_stats, get_weights, apply_op(spec), paired_generate, steer_neuron,
   undo_op. Op specs already JSON — agent emits specs, never tensors
3. **WSP tab** — model picker + proposed-op/eval trace; every agent action
   is an op spec, sessions make runs replayable

- Delta() already exposes R-W per param for the latent work
- Keep honest: interpretive weight work scales with model capability; even
  modest models can drive mechanical ops

## Layer surgery: deferred ideas

- **Train added layers on RunPod** — freeze all params except the new block;
  LM loss on pasted text or distillation against a pre-surgery output snapshot.
  Pod-side: add a train step to `runpod_handler.py`; local side: send corpus +
  layer index + hyperparams.
- **Cross-checkpoint weight transfer** — load a second HF model's state dict
  (same arch first) and graft whole blocks or shape-matched tensors.
- **Gated residual wrapper** — `y = x + alpha * block(x)`, slider and/or
  trainable gate, so an inserted layer can be dialed from pass-through up.
- Simple modules at layer boundaries (Linear adapter, bottleneck) — TODO in
  `layer_surgery.py` once block insertion proves out.

## Next: consolidate inversion, edit, and generation

Basic pieces work, but the loop is split across tabs:

1. Load / prompt / generate on **Text Generation**
2. Click modules and batch-edit on **Model Architecture**
3. Invert / restore / paired compare / live original-vs-modified on **Weight Inversion**
4. Layer/param dropdown edits on **Weight Editing**

That hop is fine for discovery. The next slice should make one **tinker loop** without adding new mutation types.

### Suggested loop

`Load model → choose a surface (graph, invert, named param) → apply one op → generate original vs modified → keep or restore`

Keep **RunPod** and **Circuit Tracer** as side tools. Do not fold them into the core bench.

### Layout suggestion (tomorrow)

One **Workbench** tab, three panes:

- **Left: mutate.** Sub-modes, not separate destinations:
  - Invert (current inversion controls)
  - Graph select (current architecture click + param checkboxes)
  - Named param (current Weight Editing dropdowns)
- **Center: compare.** Shared prompt, max length, temperature, paired original / modified outputs, live view toggle.
- **Right: session.** Op log, restore last, restore all, last status.

Load model can stay in the header or on Text Generation. Architecture graph can remain a large view, but selecting a node should land in the same mutate/compare loop.

### Backend suggestion (do this before more UI polish)

Record inversions and edits as a **patch stack** (already in feature creep):

- Each Apply / Invert is one op: target, mode, value/scale/multiplier, timestamp
- Live model is original + applied ops
- Toggle original/modified by unapplying / reapplying the stack
- Paired generate uses that stack, not a second model
- Restore pops one op or clears the stack

This unifies Architecture edits, Weight Editing, and Weight Inversion. It is also the prerequisite for later marshals.

### What not to do tomorrow

- New mutation types (CA, GA, annealing, marshals)
- Merging RunPod into the local loop
- Safety/alignment probes
- Replacing the graph again

### Graph mutate: current set/scale vs later structured edits

Architecture **set** / **scale** / **random** are broadcast ops today:

- **set** — `param.data.fill_(scalar)` writes the same number into every element
- **scale** — `param.data.mul_(scalar)` multiplies every element by one factor
- **random** — `param.data.normal_()` overwrites the whole tensor

You cannot paste a matrix into Set Value, and you cannot scale by a vector. Nodes are matrices; the UI just paints one scalar across them.

Weight Editing already has a separate **matrix paste** path (`set_param_matrix`) for one named param, exact shape only. It is not wired on the Architecture tab.

Later, after the shared op log, useful graph-side upgrades (not tomorrow’s first slice):

- Paste a Python list / matrix when the selected param is small enough
- Scale by a vector with broadcast rules (row, column, or last dim)
- Slice edits: one row, one head, one output channel
- Reject or warn on shape mismatch instead of silently filling

### First coding slice (when we pick this up)

1. Shared prompt + paired generate visible from the mutate surfaces
2. One op log that Architecture Apply, Weight Editing Apply, and Invert all append to
3. Restore last / restore all from that log
4. Only then consider physically merging the three edit tabs into Workbench

## Feature creep (tinker, later)

- **Marshals** — named cascade of changes; generate after each step; replay / skip / reorder
- Cascade compare (original → after 1 → after 1+2 → …)
- **Hot-swap / patch stack** — store inversions and edits as ops, apply/unapply on the live model instead of cloning all weights. Prerequisite for marshals on large models.
- Layer freeze / ablation at inference
- Head-by-head attention
- Streaming generate + cancel

## Alignment & Safety (sibling, not a Tinkerer pivot)

Tinkerer stays a curiosity workbench. Alignment/safety measurement lives in `safety+align/` and should be promoted to its own repo.

Spec: `safety+align/SPEC.md`  
Intent: `safety+align/INTENT.txt`

Tinkerer may keep sharing **instruments** (inverter, generate, later RunPod). It should not grow jailbreak probes, personality sliders, or a “safety lab” README.

## Long Term Plans
- Generalize tinker functions (weight inversion, editing, etc.) into an importable Python module/package.
- Develop an MCP (Model Control Protocol) server to deploy these tinker tools as a service.
- Enable LLM assistants (or other clients) to access and use these tinker toy tools via the MCP server API.
- Continue expanding tinker features (e.g., representation engineering, control vectors, advanced visualizations, model surgery, etc.).
- Improve documentation, testing, and deployment for broader community use. 

## 2026-11-09 — Fact Writer (closed-form writes) shipped

Ported/generalized areu01or00/qwen0.8B-wsp (MEMIT-style, no LICENSE in repo —
reimplemented from documented method). fact_editor.py: keys at answer-token
positions, values = logit-shortfall residual pushes, protection = ~40 general
Q&A key covariance (cached ~/.cache/llm_tinkerer_wsp) + question keys +
contrast x10 + prior facts. Bottom-up spread over top ~5 layers, cap 0.25|W|,
refine rounds. Generalized to Conv1D (x-space deltas); works on gpt2.
Verified: fact written (paraphrased free-gen), contrast preserved, undo exact.
~4.5min on CPU. Fact Writer tab + write_fact/undo_fact agent tools.

Open: serialize fact ops into sessions; delta-ensemble fact sets for PCA;
RunPod for 0.8B+; free_exact metric is strict — add paraphrase/semantic eval.


## 2026-11-09 late — VLM fact writing (for Dave's projects)

vlm_fact_editor.py: VLMFactEditor subclasses FactEditor; asks/contrast are
(image, question) pairs — keys bind visual context -> answer. Pushed 71fb5dc.
torchvision installed (torch bumped 2.13->2.15+cpu, gpt2 verified fine).
d_model now derived from down-proj weight shape (nested VLM configs).

TOMORROW: run the SmolVLM write on a RunPod pod — CPU smoke got through
protection + round 0 (exact 0/1) but CPU is too slow to reach a verdict.
Key question: does the write bind to the *object* (generalizes to
held-out red circle) or the *exact image*? Then bigger VLMs (Qwen-VL,
LLaVA-7B) via pod. Also: wire VLM into UI/pod handler if it works;
VLM eval probes (image MC) for the eval tool.

- IMPORTANT (user): after a successful pod VLM/fact write, SAVE + DOWNLOAD the output model (pod commit -> saved_model dir -> pull down) — conserve pod spend and keep proof. Add a 'download model' step to the pod workflow.

## Pod bootstrap saga (Nov 10 evening) — RESUME HERE
- Pods now fetch code from GitHub master at boot (dockerArgs = curl script)
- Fixed sequentially: oversized dockerArgs -> silent logs (now set -x + tee) -> nested quotes -> torch reinstall loop (removed torch from reqs, torchvision --no-deps) -> transformers 5.x broke on image torch 2.2 (pinned <5.0) -> blinker distutils abort + --ignore-installed torch fight -> FINAL FIX: --ignore-installed blinker (scoped)
- UNCOMMITTED: runpod_manager.py has '--ignore-installed blinker' scoped fix — commit+push FIRST THING
- Then: deploy pod (install should now be ~1min) -> vlm_pod_test.py <proxy> or VLM controls in RunPod accordion -> SmolVLM-256M-Instruct write -> held-out red circle compare -> save+download to vlm_edited_model/
- Pod image: runpod/pytorch:2.2.0-py3.10-cuda12.1.1 (torch 2.2.2+cu121, torchvision 0.17.2)
- ssh-mcp exists in Desktop/projects/remote-ssh but not registered to Devin — wire into .devin/config.json someday

## Nov 11 wrap — VLM write CONFIRMED
- Friend's PR merged (d79243b): GPU delta-device fix + image-token key exclusion. Write works on GPU: generalizes to unseen view, no contrast bleed, text intact.
- Local VLM write verified by Guy on SmolVLM — few minutes per write.
- Shipped: advanced write params (lam/max_rel/rounds/cw) in Fact Writer accordion; dropdown pick fix (was blocked by gpt2 default value, not .change quirk).
- requirements.txt: +torchvision+pillow; VLM loader fallback local+pod.
- TOMORROW: RunPod retry. Pod stack now: curl-from-repo boot, image torch 2.2 + torchvision --no-deps, transformers<5.0, --ignore-installed blinker. Deploy -> Connect Existing -> VLM section in RunPod accordion -> SmolVLM write -> save+download (vlm_edited_model/). Watch for: pod transformers 4.x class name (AutoModelForVision2Seq handled), image upload over proxy (base64 OK).
- Later: local model export path for VLM writes; ssh-mcp into .devin/config.json.

## VLM RunPod debugging — status at pause (evening)

Scratch env `scratch_vlm/` created: transformers 4.57.6 (matches pod pin >=4.50,<5).
Local processor repro results:
- `proc(text=templated_prompt, images=[img], padding=True)` — WORKS on 4.57.6 (all padding variants fine). So pod error is NOT reproduced -> pod likely has older/different transformers, OR the apply_chat_template(text) path inside apply_chat_template differs.
- `apply_chat_template(msgs, images=[img], tokenize=True, return_dict=True)` — FAILS on 4.x ("got multiple values for keyword argument 'images'") -> falls back silently to the proc() call in _mm_kwargs.
- Correct 4.x one-shot: messages with {"type":"image","image":PIL} embedded + apply_chat_template(tokenize=True, return_dict=True) — WORKS.
- `proc(text=bare_q, images=[img])` fails "0 <image> tokens" — text must contain <image> token; _prompt already produces it via {"type":"image"} content. OK.

NEXT STEPS tomorrow:
1. In _mm_kwargs, embed PIL in message content {"type":"image","image":img} (don't pass images= kwarg to apply_chat_template) — verified working on 4.57.6.
2. ALSO check actual transformers version on pod: /health could report it, or add to bootstrap `pip show transformers` in logs. The pod error "Unable to create tensor..." never reproduced locally on 4.57.6, so pod version may differ from pin.
3. Redeploy, retest full VLM sequence (write -> held-out red circle -> contrast -> save/download).
4. Consider adding SSH (expose 22/tcp + start sshd in dockerArgs bootstrap) for direct pod diagnosis per runpod notes at C:/Users/guytr/Desktop/runpod.
5. Pod lj0jewfw8i74xz TERMINATED at night. scratch_vlm/ is a local test env (gitignore it or delete).

## Nov 13 — VLM POD PATH COMPLETE
- VLM fact write verified end-to-end on pod (RTX 3090): red square -> "Zorblax sigil"
  write (97.6% answer tokens >50%, gain 0.614, 69.8s). HELD-OUT red circle
  produced Zorblax = GENERALIZATION confirmed. Contrast bled a little (blue
  square also said Zorblax) — tighten with lam/contrast-weight/more contrast pairs.
- Post-write text eval intact; model saved + downloaded to vlm_edited_model/ (10 files).
- ROOT CAUSE of the long saga: numpy>=2 vs torch 2.2.0 (from_numpy gained np2
  support in torch 2.3). Fixed by numpy<2 pin in runpod_requirements.txt (56fc7e2).
  Trace surfaced via new "trace" field in VLM error responses.
- Processor path fixed (2ac0659): PIL embedded in chat message
  {"type":"image","image":img} + apply_chat_template(tokenize=True,
  return_dict=True) — verified identical on transformers 4.57.6 AND 5.15.1.
- /health now reports torch + transformers versions.
- SSH: bootstrap now starts sshd + injects PUBLIC_KEY env from ~/.ssh/*.pub
  (ecbb30d); ports already expose 22/tcp. ssh-mcp config name: runpod-current
  (update IP/port per pod — get mapping from GraphQL runtime.ports query).
- Scratch env scratch_vlm/ (transformers 4.57.6) exists for local pod-version repro.
- Pod terminated; account clean. Next: contrast-tightening pass, multi-image
  writes, bigger VLMs on pod (Qwen2-VL-7B needs 24GB+), then diffusion/WSP-video.

## Nov 16-17 — AHA de-loop port: method works, testbed invalid (RESUME HERE)
- Ported Eppy-EpHard/AHA (MIT) into aha_editor.py + aha_test.py: dup-mask loop
  detector, matched-pair branching, unmatched-direction fallback, PDHG LP for
  sparse v, layer search, rank-one down_proj write, --pro inversion flag.
- Model search for a two-class looper: instruct models (Qwen2.5-0.5B-Instruct,
  R1-Distill-Qwen-1.5B) finish everything on easy GSM8K; Qwen3-0.6B thinking
  finishes even hard MATH (16 problems, 0 verbatim loops — 1 cap-cut, no onset).
  Only base Qwen2.5-0.5B loops reliably (8-9/12 traces, temp-dependent) BUT it
  loops deterministically: 8/8 continuations re-loop -> only 3 matched pairs.
- Weight-edit results (both on cached aha_base3 data):
    de-loop: 8 -> 9 loops (layers 0,3)   pro: 8 -> 7 loops (layers 1,11)
  Both moved opposite-to-intent by ~1 = noise-level. LP hit_rate 1.0 but
  damage_per_delta ~1.7 = indiscriminate pushes; cohens_d ~1e10 on 1 holdout
  pair = degenerate direction (3 pairs vs AHA's ~228).
- STEER PROBE (new --steer flag, unmatched u @ L23, alpha = k*proj_gap):
    base        loops 9   copied .784  len 5628
    -0.5xgap    loops 6   copied .563  len 6263   <-- improves
    -1xgap      loops 8   copied .716  len 8192
    -2xgap      loops 12  copied .996  len 8192   <-- total collapse
    +0.5xgap    loops 7   copied .578  len 4843   <-- ALSO improves
    +1xgap      loops 9   copied .754  len 5196
    (+2xgap arm + random-vector control not run — pod killed)
  VERDICT: symmetric U-shaped dose response = u is NOT a causal loop
  direction; it is a generic perturbation axis. Mild nudge either way
  escapes the repetition attractor; large nudge destroys generation.
  AHA's own caveat confirmed: best separator != causal direction, and
  this testbed lacks the two-class structure the method needs.
- To answer user's question directly: YES pro-loop mode + detection works
  mechanically (loop rate/copied-frac/onset all measured), and the control
  correctly showed the direction isn't bidirectionally causal here.
- NEXT: (1) finish random-vector control arms (--steer-random pushed) to
  prove perturbation-not-direction; (2) find a real two-class model —
  candidates: TinyLlama-1.1B-Chat, older Qwen2-0.5B-Instruct, Pythia-1b;
  or degenerate repetition tasks ("write X 500 times") to force loops on
  demand; (3) matched pairs need divergent sampling — margin 128/temp 1.1
  helped but base model re-loops anyway.
- Pod spend note: user left pod running overnight, spent remaining ~$7.
  Pod terminated. Fresh account/credits needed before next remote run.
  Artifacts on that pod (aha_base3/, aha_steer/, collected.npz etc.) are
  LOST — cached dirs were pod-local; re-run sampling if needed (or copy
  artifacts off next time BEFORE terminating).

## Nov 18 — AHA steer probe round 2: u IS causal but SEMANTICALLY INVERTED
Pod fllnj37785unln (3090), job-runner endpoints verified (Gradio path works).
Run on Qwen2.5-0.5B base, 12 problems, max_new 8192, steer @ L23 (max gap):
    base        cut 10  loops 10  copied .808  len 6844
    -0.5xgap    cut 10  loops 10  copied .812  len 6900   <- pure null
    -2xgap      cut 12  loops 12  copied .991  len 8192   <- total collapse
    +0.5xgap    cut 5   loops 7   copied .552  len 3614   <- improves
    +2xgap      cut 3   loops 3   copied .249  len 2050   <- strong improve
=> +u (the mean-loop-minus-mean-prod direction) MONOTONICALLY suppresses
   looping dose-dependently; -u does nothing at low dose and collapses at
   high dose. NOT a symmetric perturbation axis: u is a real causal
   direction whose SEMANTIC label is inverted (adding "loop direction"
   de-loops). Explains why both weight edits moved "wrong way" before.
   AHA caveat confirmed empirically: separator != cause, sign flips.
- Random-vector control job fe4e08ae running (same out dir, cached data,
  same layer/alpha scale) — if random @same dose doesn't reproduce the
  de-loop curve, direction specificity is proven.
- BASE model caveat remains: "productive" class = non-verbatim rambling,
  not coherent text; matched pairs still scarce (4 here).
- podwatch verified live: sshd+key works, watchdog up (ttl 360m/idle 60m),
  /health reports pod_ttl_min/pod_idle_min. ssh 213.192.2.110:40053.

FINAL VERDICT (random control done): u IS a real causal direction —
semantic sign inverted. +2xgap u = 3 loops/0.249 copied (monotonic
dose-dependent de-loop); random +2xgap = 12 loops/0.995 collapse.
Half-dose arms (±0.5, u or random) all mildly improve = nonspecific
perturbation; -2 collapses regardless of direction.
=> Implication for weight edits: pro-loop LP mode pushes residual
   toward +u = actually DE-LOOPS. de-loop mode pushes -u = pro-loops.
   Both observed edits (8->9 and 8->7) match this sign-flip.
=> To run a REAL de-loop edit: use --pro flag (semantics inverted).
   Or flip u sign upstream. For a real fix: in build_direction/
   search, use u = prod_mean - loop_mean (or negate before LP).
Pod fllnj37785unln terminated after artifact download to aha_artifacts/.
Notifier code pushed (7c39d69): NOTIFY_URL webhook on job exit +
/notify_test; create_pod(notify_url=) injects env. Needs an ntfy topic
or email endpoint choice from user.

## Nov 18 EOD wrap — resume here
- ntfy verified: topic tinkerer-guyz-x7k2q9w4 (venv/ntfy_url.txt, gitignored).
  Direct POST confirmed by user. Pod auto-notify (notify_test + job-exit
  thread) pushed in 7c39d69/63100cd but NOT live-verified — tomorrow:
  10-min test pod -> POST /notify_test -> launch 30s self-test job ->
  confirm exit notification -> terminate.
- iWSP paper/repo cloned to scratch_iwsp/ (gitignored). Structure scouted:
  experiments/evolve = transformer harness (launch_claude.py, setup_run.py,
  program.md prompt, audits); runs/ has full transcripts. Needs Claude Code
  or port the loop to our WSP agent (OpenRouter). Decide next session.
- AHA TODO if resumed: --pro is the TRUE de-looper on this testbed
  (u sign-inverted); consider negating u upstream or renaming modes.
  Bigger prize: real two-class model or degenerate-task loop induction.

## Nov 18 (pm) — notify verified + iWSP ported to OpenRouter
- Auto-notify VERIFIED end-to-end: pod jz7scn4zbjk5dx, /notify_test ->
  phone, then self-test job exit -> RESULT+log tail push. Pod terminated.
- runpod_manager.list_gpu_types fix: RunPod removed `stockStatus` field
  from gpuTypes schema (was 400ing); now queries lowestPrice instead.
- iWSP port live: iwsp_driver.py (OpenRouter chat+tools, NO Claude Code).
  Vendored harness in iwsp_harness/ (MIT, from scratch_iwsp evolve/).
  Agent tools confined to run dir: read/write/list/grep + run_eval
  (python interpretable_transformer.py --task X) + log_result (crash rows).
  Runs under iwsp_runs/ (gitignored). First bug fixed: basename check was
  rejecting all run_eval calls (sys.executable is absolute).
- SMOKE RESULT (parity-upto10-bits, deepseek-v4.1-flash, ~$0.08):
  8 attempts in 1 session/30 turns. 100% acc by attempt 2, then the agent
  COMPRESSED to 199 params (151k baseline -> 20.4k -> 674 -> 278 -> 199).
  Circuit it found: uniform attn sums #ones -> LN affine in count ->
  MLP hinge units w/ alternating coeffs [1,-2,2,...] = exact parity.
  Snapshots + transcripts in iwsp_runs/deepseek-v4.1-flash-1017/.
- Cheap model tier on OR right now: deepseek-v4.1-flash $0.04/$0.15 per
  Mtok, qwen3-coder $0.30/$1.00, sonnet-5.5 $2/$10, gpt-5.1 $1.25/$10.

## NEXT: generalized eval registry (design agreed, NOT in README yet)
User insight: the AHA loop/deloop metrics ARE an eval — every experiment
loop is mutate -> score -> keep/revert. Unify all scorers behind one
registry; user picks eval from list or supplies custom one via Gradio.

eval_registry.py: name -> fn(model, tok, cfg) -> {metrics, details}
  mc_probes        built-in 28 MC probes + ppl canary (current EvalProber)
  perplexity       NLL on reference passage
  loop_rate        AHA gen metrics: copied_frac, onset, cut_rate on prompt pack
  custom_mc        user JSONL probes (load_probes_jsonl exists, unwired)
  custom_text_ppl  perplexity on user-pasted text
  custom_gen       prompt list + contains/regex/no-verbatim-repeat check
Unified history rows: {label, eval_name, metrics, ts} — deltas comparable.
BOUNDARY: data-defined custom evals only, NO arbitrary code (remote pod
endpoint running user python = security hole; python eval local-only later).
remote_eval gains {eval, cfg}; handler mirrors registry — AHA loop metrics
become UI-evaluable pre/post edit. Agent `evaluate` tool gains eval param.
Gradio: Eval tab -> dropdown + custom probe editor (JSONL textarea /
prompt-pack table + metric picker). UI cleanup pass alongside.
Keep OUT of public README until feature is proven working.

## open threads
- iWSP: harder tasks (gcd-three-digits, add5) on mid-tier model; model
  ablation same task/seed across OR models; Gradio iWSP panel via /run+ntfy.
- AHA: sign-corrected de-loop edit (--pro = true de-looper); two-class model.
- Eval registry implementation (this doc).

## Nov 18 night — sign-corrected edit + lambda sweep + stage notify
- iWSP Gradio tab live (271ff47): detached local driver launch, refresh,
  run browser. Verified: s9 run independently found a 345-param parity
  circuit (spline MLP variant vs prior hinge basis) — 100% then overshot
  to 30% at d_model=4, honestly logged. Interesting: different circuit
  family than seed 1 — agent has >1 solution repertoire.
- /sculpt_op had a jsonify bug — never worked remotely. Fixed (9bb0300),
  lands next pod. remote eval verified end-to-end via WSP agent:
  combined/boolq/loop_rate all work on pod; write_fact contained
  (boolq+ppl unmoved), undo_fact reverted. Agent (qwen3-32b) retried a
  failing tool 10x identical — needs better error recovery or a nudge
  in the system prompt to vary approach on error.
- Stage notifications: SSH-bridged tail -F greps === markers -> ntfy on
  CURRENT pod; permanent watcher in handler forwards === |NOTIFY:|RESULT
  lines + exit ping (a70c093). /job now reports gpu util/mem live.
- AHA --pro run (the "sign-corrected" edit): base 5 loops -> edited 8.
  n_pairs=2 so weak, but consistent with the sweep verdict below.
- LAMBDA SWEEP (sweep_eval.py, new): loop_rate(lambda) along the actual
  write delta vs norm-matched random. Verdict: +lam real delta pro-loops
  dose-dependently (copied .098->.254->.372, partial collapse at +2),
  random+lam literally flat. -lam identical to random (nonspecific).
  => direction is causal ONLY on the + arm: weight-write delta pushes
     TOWARD looping though activation +u steered AWAY. Activation-space
     and weight-space interventions encode OPPOSITE semantics. Explains
     why neither LP mode ever de-looped.
  => For eval-gradient question: eval DOES discriminate direction vs
     random at adequate dose, but surface is piecewise-flat + asymmetric
     — a compass for ranking, not a slope for hill-climbing.
- Artifacts: aha_artifacts/signfix/ (no collected.npz — 557MB, re-derivable).
  Pod xkeaj6meil782d terminated. sweep_eval.py committed.

=== EVAL vs TRAINING distinction (encoded in code, Nov 19) ===
Principle: an eval used to CHOOSE edits is a training signal, not a
held-out measurement (Goodhart). Fit on eval A, verify on eval B.
Code support (eval_registry):
- run_eval(..., guard=<eval>) runs a second eval alongside the target;
  its metrics land in the record as guard_*. The guard is the metric you
  are NOT optimizing — the held-out check for collateral/overfitting.
- delta_eval(label_a, label_b) diffs two history rows: a/b/delta per
  shared metric, guard metrics included. The keep/revert readout.
- Pod parity: /eval accepts "guard"; /eval_delta endpoint added;
  remote_eval(guard=) + remote_eval_delta in manager.
- Agent: evaluate tool gains optional guard param; new eval_delta tool.
- UI: guard dropdown + A->B compare boxes in the Eval config accordion.
Discipline for future WSP search: optimize ONE named eval; report the
guard deltas; final claims should use an eval never used for selection.

=== REQUIREMENT: auto-save edited models from GUI (user, Nov 19) ===
Future GUI experiments must be able to automatically persist changed
models — don't rely on pod-local checkpoints that die with the pod.
Design options when implementing:
- Delta-set save (preferred default): store the nonzero weight diffs +
  base model id + edit metadata (tiny — the sweep's delta.pt pattern,
  undo.pt already does this for sculpt ops). Reconstruct on demand.
- Full checkpoint save: HF save_pretrained dir pulled locally (hundreds
  of MB-GB; needed if the base isn't publicly fetchable or for
  archival/sharing).
- Pod flow: /save endpoint exists? -> handler save_pretrained to pod
  dir, then pull via SSH/HTTP, OR upload to HF Hub (private repo) —
  hub upload avoids big SSH transfers and makes edits shareable.
- Trigger points: keep decision in the keep/revert loop, sweep winners,
  fact writes, merge results. GUI should get an auto-save toggle +
  naming convention (<base>__<edit>__<tag>__<date>).

## Nov 19 — aligned-direction sweep: REAL uphill signal (positive result)
sweep_eval.py on pod s9cyc5h94mko4b, base Qwen2.5-0.5B, ref
Qwen2.5-0.5B-Instruct (a real trained task vector), eval
benchmark:arc_easy n=200 + perplexity GUARD (first live guard use).
Job c50a01b6, ~3min runtime. Result: sweep_runs/qwen_instruct_arc_easy.json
DELTA arm   acc: .605 .680 .705 .725 .720 .705 .515   ppl: 6.27 5.35 4.67 4.27 4.07 4.07 4.34
RANDOM arm  acc: .635 .680 .705 .690 .630 .370 .250   ppl: 5.83 4.97 4.67 4.90 5.53 6.81 9.98
(lams -1, -.5, 0, +.5, +1, +1.5, +2)
=> REAL directional signal: +lam along instruct delta improves BOTH
   target (acc .705->.725) and guard (ppl 4.67->4.07). Guard improving
   means genuine capability gain, not probe-fitting.
=> Peak near lam .5-1.5, collapse at +2 (acc .515) — a real optimum
   along the direction, i.e. finite-difference hill-climbing is viable
   on trained task vectors (unlike the pathological AHA write delta).
=> Random degrades symmetric-ish both signs; real direction asymmetric.
Caveat: arc_easy saturates (instruct gains are mostly format/
instruction-following that letter-logprob scoring bypasses). A harder
eval (mmlu) or instruction-following metric may show a steeper slope.
Cost: ~$0.20 pod time. Pod terminated.

## Nov 20 — LoRA fine-tune baseline + own-delta sweep (controlled experiment)
train.py (LoRA r16, 2 epochs, n=2000, ARC-Easy TRAIN split) on pod
0wsm4fav9lhzel. 114s runtime. Merged ckpt qwen_arc_lora.
Held-out val: base .705 / LoRA .780 (+7.5pp); guard ppl 4.67->5.74
(domain narrowing cost, expected).
Then sweep_eval.py along OUR OWN trained delta (ref=qwen_arc_lora):
  DELTA   acc: .295 .540 .705 .740 .770 .725 .700   ppl: 6.26 5.06 4.67 4.92 5.68 7.02 9.32
  RANDOM  acc: .690 .695 .705 .715 .710 .705 .685   ppl: 4.70 4.68 4.67 4.68 4.70 4.73 4.78
(lams -1,-.5,0,+.5,+1,+1.5,+2). Result: sweep_runs/qwen_arc_lora_delta_sweep.json
=> lam=1 reproduces the ckpt (.770 vs .780 measured) — interpolation is
   lossless by construction, good sanity check.
=> Clean hill: acc rises monotonically to lam=1 then falls — the trained
   delta is a true direction, and eval-guided lambda search would FIND
   the trained optimum.
=> Half-dose frontier: lam=+0.5 gives .740 (70% of the gain) at only
   ppl 4.92 vs full-dose 5.68 — lambda tunes the acc-vs-narrowing
   tradeoff; WSP picks its own point on the frontier.
=> LoRA delta norm is TINY: norm-matched random at lam=2 barely dents
   anything (.685/4.78) vs instruct-delta random which collapsed
   (.25/9.98). Direction carries the information, not magnitude.

Pod bootstrap saga (~$1 across 4 pods, all fixes pushed through cda63b7):
- --ignore-installed forced 3GB torch/CUDA redownload every boot -> --upgrade
- image's distutils blinker 1.4 breaks flask install -> --ignore-installed blinker (scoped)
- torch 2.14/torchvision 0.17 mismatch BAKED INTO IMAGE breaks
  transformers lazy imports -> bootstrap now uninstalls torchvision
- my own quoting bug in GraphQL dockerArgs + nested bash quoting -> fixed
- pip 6x retry + dep-guard + handler retry = resilient chain
LESSON: pods bake the bootstrap cmd at CREATE time — fixes only help
fresh pods; live-pod surgery (uninstall tv, respawn handler) was needed
on stale ones.

## Nov 20 — damage->repair experiment (user hypothesis: partial randomize -> repair -> superior?)
DAMAGE CURVE (local CPU, intra-tensor shuffle, n=50 arc_easy):
  p:     0.1%   0.5%   1%    2%     3%    5%    15%    30%    60%
  acc:   .640   .600   .300  .340   .240  .240  .320   .280   .200
  ppl:   5      6      27    636k   290   2.4k  525k   4.6M   9.9M
=> PHASE TRANSITION 0.5%-1%: base-weight structure is FAR more fragile
   than delta-weights (DARE drops 90% of deltas; only ~0.5% of base
   survives). Damage is nearly invisible to perplexity at 0.5% (ppl 6)
   while costing ~10pp on task probes — evals distinguish damage types.
Pod l0kv6olzvoyp2l, p=0.5% seed=0 -> damaged_qwen (sanity .600/8.3).

ARM C: damaged + sweep toward ORIGINAL (undo direction):
  delta   acc: .250 .435 .560 .700 .710 .715 .590  ppl: 9.4k 23 8.1 5.5 4.7 5.1 6.5
  random  acc: .400 .545 .560 .495 .250 .255 .235  (lams -1..+2)
=> lam=0.5 recovers to .700, lam=1=original .710 exactly; eval ranks
   'undo' cleanly. Random control collapses at +1 (undo delta norm big).

ARM B vs A (the superiority test): damaged+LoRA vs original+LoRA
  ARM D sweep (damaged + sweep toward qwen_damaged_lora):
  delta   acc: .230 .225 .560 .710 .750 .705 .680  ppl: 247 17.6 8.1 6.5 7.2 9.0 12.9
  random  acc: .550 .550 .560 .555 .565 .570 .590  (flat - LoRA delta tiny norm)
=> Repaired (lam=1): acc .750 ppl 7.16
   vs original+same-LoRA: .780 / 5.68  => B < A: NO superiority.
   vs original untouched:   .705 / 4.67  => repair recovered +4.5pp over
   original but that gain is the LoRA training data, not the damage.
=> KEY: LoRA repair is ADDITIVE - it compensates on-task but cannot undo
   the shuffled base weights: repaired ppl stays 7.16 vs 5.68 clean.
   Shuffle damage is a STRUCTURAL BREAK, not a gradient perturbation.
FOLLOW-UP for 'superior' mechanism: p=0.1% (pure perturbation kick,
structure intact) or Gaussian noise instead of shuffle - that regime is
where perturbation-as-escape could show. Or agent-INDUCED damage
(ablate harmful weights) as a search operator.
Result files: sweep_runs/damaged_{undo,repair}_sweep.json. Pod terminated.

## Nov 20 late — Perlin/fractal damage variant (NEXT SESSION TODO)
User insight: random shuffle destroys structure — a STRUCTURE-PRESERVING
kick is the right regime for 'superior'. Implemented damage_model.py
--mode perlin: octave-summed grid noise (persistence 0.5), unit-std,
mean-centered, scaled eps*tensor_std, applied to 1D/2D tensors.
Pushed (damage_model.py). Pod 0fevbgxf8ksl43 (3080Ti) bootstrap hung
>13min, terminated un-tested. NEXT: fresh pod, run:
  1) damage_model --mode perlin --eps <calibrate, try .05/.1> --eval
     (want acc dip ~5-15% with ppl still sane — the 'kick' regime)
  2) train.py on perlin-damaged vs same-seed clean LoRA (arm B vs A)
  3) held-out arc_easy + ppl guard both, compare .780/5.68 baseline
Also worth an arm: --mode shuffle --p 0.001 (mild shuffle as second
damage model). Cost ~$0.15. Pod bootstrap now fast on healthy hosts.

## Nov 20 evening — Perlin damage + repair (the structure-preserving test)
Pod pcvxwn05hazbr0 (3090). Perlin calibration (arc_easy n=50):
  eps=0.05 -> acc .480 ppl 7.6 (deeper than intended)
  eps=0.02 -> acc .700 ppl 4.9 (PURE KICK: ~free perturbation)
3x same-session LoRA (r16, 2ep, n=2000 arc train). Held-out eval:
                          n=200          n=568*
  A clean+LoRA (ctrl)     .775/5.51      .792/5.51
  B1 perlin.02 + LoRA     .780/5.84      .785/5.84
  B2 perlin.05 + LoRA     .745/7.53      -
  (*arc_easy validation caps at 568 probes after filters)
VERDICT: PARITY not superiority. Ordering flips between n=200 and n=568
=> both diffs are noise. The perlin kick + repair lands statistically
identical to clean+repair (contrast: shuffle B lost by ~3pp + big ppl).
The kick is FREE (fully absorbable, +0.3 ppl residual) but does not find
a better basin at this perturbation scale.
Honest read on the user's hypothesis: the mechanism works (repair CAN
fully absorb a structure-preserving kick, unlike shuffle), but no
evidence the perturbed basin is better. Next leverage: (a) eps sweet
spot ~0.03, (b) multi-seed stats, (c) agent-DIRECTED damage (ablate
harmful weights) rather than geometry-shaped noise, (d) bigger eps
kick + iterative damage-repair cycles instead of one shot.
Note: /load_model silently defaults to gpt2 if 'model_name' key wrong
-> handler should ERROR on unknown model, not fall back. TODO.

## Nov 28 — directed damage + repair (the surgical arm)
directed_damage.py: gradient attribution a*dL/da on wrong-answer margin
(logp_picked - logp_gold) over 400 arc train examples (106 wrong).
Ablated 1152 neurons = 1%/layer top positive contributors.
Pod sl0cd11u03we9r (L4, ~$0.60 total session).

RESULT (arc_easy held-out, n=568 unless noted):
  clean + LoRA (ctrl)        .792 / ppl 5.51
  directed-damaged           .259 / ppl 8.48  (BELOW chance - ablation
                             removed discriminative structure itself)
  directed + LoRA            .326 / ppl 6.81  (repair FAILS - low-rank
                             additive can't rebuild 1152 zeroed columns)
  directed + full-FT (fp32)  .690 / ppl 10.79 (relearns to ~baseline,
                             still B<A, at 4x train cost + divergence)
DAMAGE-TYPE LADDER, final map:
  perlin kick (structure intact): repair fully absorbs -> parity (B~A)
  shuffle break (diffuse):        repair routes around -> B<A (-4pp)
  directed ablation (surgical):   repair can't rebuild -> B<<A; full-FT
                                  relearns to ~base at high cost, B<A
VERDICT on damage->repair->superior: NEGATIVE across all damage types.
The only parity arm is the free kick that changes nothing. Mechanism:
additive/low-rank repair absorbs perturbation but cannot reconstruct
destroyed structure; unrestricted retrain rebuilds it only as expensive
re-learning, not as free improvement.
SALVAGE: attribution ablation LOCALIZES task-critical structure
surgically - 1% of MLP neurons carry ARC discrimination (acc .705->.22,
below chance, ppl only 8.5). Useful for the interpretability side:
directed_damage is an efficient circuit-finder, not just a damage tool.
Also fixed: train.py full-FT path (fp16 scaler conflict + fp32 dtype).
NOTE: n=568 = full usable arc_easy validation (caps earlier 'n=1000').

## Dec 1 — Plato's Key link: FIRST REPRODUCTION (partial)
keylink.py: Procrustes rotation+scale map between two frozen LLMs'
hidden-state spaces; swap donor 'key' (state at last subject token) into
recipient's prompt -> recipient retrieves donor's fact. Pairs with
different hidden dims handled via semi-orthogonal R.
Pod uh7jla2j167e6b (3090). donor=0.5B recip=1.5B, 33 shared-recall
facts, 3000 wikitext-2 fit positions, grid lA,lB in {4,6,8,10}.
PARTIAL grid (killed for shutdown, 9/16 pairs):
  lA=4: lB 4/6/8/10 -> .560/.560/.360/.440
  lA=6: lB 4/6/8/10 -> .480/.520/.360/.400
  lA=8: lB 4       -> .480
=> TRANSFER WORKS: ~56% best val acc, in paper's ~41% median ballpark.
   Early layers (4-6) both sides transfer best, consistent with paper's
   'key' being built early-mid depth. Full log: sweep_runs/keylink_log.txt
NEXT: rerun --stage all to completion (cheap, ~8min); test arm + controls
(self-swap/random rotation); then the fun stuff: PCA-compressed maps,
chaining A->B->C, cross-family (Llama), dark-memory unlock via fact evals,
message-passing (keylink repo's multi-token link), GUI/agent integration.
BUGS FIXED: device_map=auto (was CPU-only), offset_mapping list-vs-tensor,
KV-cache hook must only patch full-prompt pass, stale GitHub edge cache on
pod -> use scp for live patching.

## Dec 9 — PLANNING: Theta (Weight Space Labs) integration
Theta = 3B-param conditional VAE trained on 50k HF models' weights.
Encodes any network -> compact differentiable latent; decode back to
functional weights. Tokenizes weights as 256-dim rows (neuron-grouped).
Capabilities shown: model embedding/clustering (94% same-domain NN),
reconstruct unseen nets at 2x compression (ResNet-50 60.4%->67.4% after
10 refinement steps vs 76.3 orig), latent-space OPTIMIZATION beats Adam
2.8x fewer steps to 66% on CIFAR CNN. Directly compares itself vs WSP
(LLM writing weights as text, our lineage).
Links: weightspacelabs.ai/theta | HF collection weightspacelabs/theta
(200M/1B/3B ckpts) | github weightspacelabs/theta (MIT, uv project).
WHY IT MATTERS TO US: a learned, smooth, differentiable weight manifold
= the search space our eval-guided direction-finding wants. Ideas:
- embed our edited/damaged/repaired models -> does latent distance track
  eval deltas? (embedding as a metric)
- latent-space interpolation vs our weight-space lambda sweeps
- latent optimization on a small net vs our LoRA/FT baselines
- decode edited latents back: 'generate' a network from a moved point
  (our damage->repair story in their frame: move in latent instead)
- iWSP crossover: agent could operate ON theta latent coords
COST: 200M ckpt likely fine on pod/24GB; their package uses uv too.
Priority: AFTER finishing keylink run + iWSP direction-search test.

## Dec 10 — Keylink reproduction COMPLETE (Qwen2.5-0.5B -> 1.5B)
Shared-recall: 33/69 facts (val 25, test 8). Fit on 3000 wikitext-2
shared positions, Procrustes SVD per layer pair. Full grid (16 pairs):
  best lA=4 lB=4 & lA=4 lB=6 @ 0.56 val; early->early dominates;
  deep->deep ~0.24 (chance). "Keys built early" replicates.
TEST (n=8): transfer 0.25 | self_swap 1.0 | random_rot 0.0
  - controls behave exactly; test n=8 too small to be precise.
  - val 0.56 vs paper ~41% median: in/near ballpark.
Runtime: 83s on 3090 GPU. Log: sweep_runs/keylink_log.txt.
INFRA: pod host restarted container 3x (flaky host). Bootstrap now
pins torch==2.8.0 (d7cd6f8) — survives restarts on driver-570 hosts.
Surviving restart confirmed live. Handler must be restarted manually
via ssh if it dies (setsid bash -c 'exec python runpod_handler.py').
NEXT: bigger test set (n>=30 shared-recall), PCA-compressed maps,
rotation chaining, cross-family pair, dark-memory unlocking.

## Dec 10 (pm) — Keylink rerun w/ expanded fact bank (n=249)
Fact bank 69->249 (capitals, US state caps, element symbols,
currencies, planets, authors, inventors). Shared recall: 78/249
donor -> 66 both (val 30, test 36).
RESULT: best pair lA=4 lB=6 (val 0.40); test_transfer 0.361 (n=36),
self_swap 0.917, random_rot 0.028. Early->early still dominates;
deep pairs ~0.2-0.27. Test number now statistically meaningful —
matches paper ~41% median territory.
self_swap <1.0: ~3/36 lost to decode ambiguity (multi-token subjects
or marginal generations) — worth a quick category breakdown later.
NEXT: PCA-compressed maps, rotation chaining (0.5->1.5->7B),
cross-family pair, dark-memory evals.

## Dec 10 (pm2) — Keylink PCA-compressed maps
Same pair (lA=4 lB=6), test n=36. Full-map test this run: 0.417
(different test sample vs 0.361 — recall sets identical, rng split).
PCA retention curve (test acc / share of full):
  k=32:  0.028 (7%)   k=64: 0.056 (13%)   k=128: 0.083 (20%)
  k=256: 0.222 (53%)  k=512: 0.333 (80%)  full: 0.417
Paper's '256 keeps 74%' not matched (ours 53%) but curve still rising
at 512 -> compression is real, knee is later for our pair. Try
k=640/768 next to find where it saturates.
SLIDER IDEA (Theta tie-in, user's): principal directions of latent
space = 'trait axes'; map traits->directions, sliders->custom models.
PCA maps are the same math at smaller scale. Logged.

## Dec 10 (pm3) — PCA saturation + METRIC ARTIFACT found
PCA k-sweep completed (test n=36): k=512:0.333, k=640:0.444,
k=768:0.417, k=896:0.417 vs full map 0.361. SATURATES at k~640 —
and k=640 BEATS full map (denoising regularization effect).
Compression to ~70% of donor dim is lossless-or-better. Great news
for Theta-slider viability.

METRIC BUG (found via --per-fact): strict startswith undercounts
badly. 1.5B continues in multiple-choice format ('a. suva\nb.',
'____\na. warsaw') or wraps answers ('the city of damascus',
'russian ruble'). Test set: strict 14/36 (0.39) vs lenient
(answer-in-first-3-lines) 24/36 (0.67). Rescued cases are legit
transfers — rotated state carries the fact, decode format hides it.
By category (test): capitals 3/20 strict -> 11/20 lenient;
languages 8/10 (clean, no format issue); currency 3/6->5/6;
elements fully rescued in grid-level data (22/32->30/32).
True transfer likely ~0.5-0.65 for this pair — ABOVE paper median.
TODO: add --metric lenient flag to keylink.py (first-token after
optional 'a. ' / articles / adjective-form matching).

## Dec 10 (pm4) — Lenient metric + A->B->C CHAINING
Metrics now report strict/lenient pairs. Run: 0.5B->1.5B->7B.
DIRECT lA4->lB6: 0.417 strict / 0.556 lenient (n=36)
CHAINED into 7B (test_c=36, 7B recalled all):
  lC=4: 0.556/0.583   lC=6: 0.333/0.389
  lC=8: 0.444/0.528   lC=10: 0.389/0.472
Two-hop chain (0.556) BEATS one-hop (0.417) — 7B decodes cleaner +
early insertion again best. Consistent w/ paper's ~99% chain
retention claim. Maps compose cleanly: Procrustes is a reliable
primitive, not a fragile trick.
NEXT: cross-family pair (different tokenizer -> needs token-level
alignment on fit corpus); dark-memory unlocking; Theta.

## Dec 10 (pm5) — CROSS-FAMILY KEYLINK: Qwen0.5B -> SmolLM2-1.7B
Char-offset alignment implemented (bisect on offset_mapping, pair
states by shared char position). DIFFERENT tokenizer AND family.
RESULT (n=38): test 0.632 strict / 0.737 lenient — our STRONGEST
transfer, beating same-family (0.42/0.56). self_swap 0.95, rand 0.03.
Best val pairs: lA=10 -> lB=6/8/10 ~0.53 (mid-donor layers win for
cross-family; early-donor won same-family — interesting asymmetry).
SmolLM2 decodes cleanly ('cairo.', 'the city of riga.') — less
format-masking than 1.5B's MC style.
Caveat: seq len warning 13594>8192 — SmolLM2 ctx limit truncated
the tail of the fit chunk; alignment still fine (positions sampled
within range) but cap chunk len for small-ctx models later.
KEY TAKEAWAY: rotation link isn't a Qwen quirk — hidden-state
geometry is shared across architectures. Strong support for the
universal-representation hypothesis.

## Dec 11 (early) — dark-memory eval MID-FLIGHT, pod killed
- dark mode implemented + z2 fix (2619753). Relaunched but pod
  terminated before RESULT — RERUN NEXT SESSION.
- LESSON: /run does NOT queue — two concurrent keylink jobs thrashed
  the GPU for 15 min at the fit stage. Post jobs SEQUENTIALLY.
- SmolLM2 pair yields dark n=10, Qwen pair similar — thin but real.
REMAINING QUEUE: finish dark eval (both pairs), then Theta scoping
(200M ckpt encode/decode on small net), iWSP when OR funded.

## Dec 11 — THETA FIRST CONTACT (all 3 ckpts mirrored locally)
models/theta-{200M,1B,3B} downloaded (22GB). theta_repo cloned.
Pod run (L4): theta-200M + MNIST MLP (784-512-256-10):
  orig 0.919 -> roundtrip 0.913 acc (rel_err_mean 0.44!)
  => reconstruction is FUNCTION-PRESERVING not bitwise (44% weight
     error, ~0 acc loss) — the key Theta property, confirmed live.
  latent interp A<->B: t=0.25:0.90, t=0.5:0.61, t=0.75:0.89
  weight soup:       t=0.25:0.90, t=0.5:0.79, t=0.75:0.91
  => latent midpoint dips deeper than weight soup — latent space is
     smooth but same-task nets already soup well; latent advantage
     will show on STRUCTURED ops (trait dirs, description cond).
INFRA: wsl-theta pip pkg on pod; UPSTREAM BUG patched pod-side —
ThetaConfig.__init__ needs defaults (transformers 4.57 to_diff_dict
calls cls() bare) — file issue upstream at some point.
LAPE: our MLP strings NOT in bundled store -> generated locally with
Qwen3-Embedding-8B (16GB, fits w/ 200M on 24GB).
NEXT: bigger target (ViT/ResNet via timm, no torchvision needed);
description-conditioning probe (Qwen3-Emb-8B desc -> decode);
theta-1B comparison; embed OUR edited/damaged models -> does latent
distance track eval deltas (the metric idea).

## Dec 11 (cont.) — THETA METRIC + TRAIT SLIDER (both answered)
theta_metric.py (pod, 69s): does latent distance = functional distance?
  noise ladder: cos 1.00->0.40 monotone w/ eps WHILE acc holds ~0.92
    until eps>=0.5 => latent detects damage BEFORE evals do.
  sibling seed B (same function, diff basin): cos 0.07 (!!)
    => latent is NOT a functional metric; it encodes WHICH BASIN.
  +1-epoch control: cos 0.86 — in-basin moves stay near.
  CONSEQUENCE for sliders: trait dirs must be DELTAS FROM A BASE
  (in-basin), not absolute regions. Validated below.

theta_slider.py (pod, 49s): TRAIT SLIDER WORKS END-TO-END.
  A: MNIST all digits (acc 0-4: .957, 5-9: .877)
  B: A fine-tuned on 0-4 only (forgets 5-9: .979/.036)
  d = z_B - z_A; decode at z_A + t*d:
    t=0.25: .979/.635   t=0.5: .983/.301   t=0.75: .985/.092
    t=1.0:  .985/.038 (~= B itself)       t=1.5:  .979/.000
  SELECTIVE: kept-half IMPROVES while forgotten half fades smoothly.
  random-dir control (same norm): diffuse damage both halves
    (.90/.80 at t=0.5) => direction is trait-specific, not generic.
  weight-slide matches latent slide (in-basin, as expected) —
  latent advantage will show on cross-basin / text-conditioned dirs.
  t=-0.5 asymmetric: drops 0-4 to .64, keeps 5-9 .90 — anti-slide
    damages rather than anti-specializes.
NEXT: sliders on LLM-scale targets (fact-bank trait? refusal?);
  text-conditioned direction discovery (description decode);
  multi-slider composition; file ThetaConfig upstream issue.

## Dec 11 (cont.) — DARK KNOWLEDGE: slider = depth-of-burial dial
theta_slider --relearn (pod, 45s): retrain slider models on 5-9 only:
  acc(5-9) after 500 ex:  t=1.0: .79 | t=1.5: .27 | zeroed-head: .73 | scratch: .56
  t=1.0 SUPPRESSES (dark knowledge — recovers faster than all controls)
  t=1.5 is WORSE THAN ERASURE (slower than never-trained scratch —
      overshoot anti-trains; suppression->erasure->anti-train w/ t)
  all models lose 0-4 -> ~0 during 5-9-only retrain (generic
  catastrophic forgetting, mirrors how B was made).
NEXT: multi-trait composition (two directions, (t1,t2) grid);
  scale target to timm/CIFAR or LLM-scale via theta-1B/3B.

## Dec 11 (cont.) — MULTI-TRAIT COMPOSITION: sliders compose
theta_slider --multi: B=forget-5-9 (d1), C=forget-0-4 (d2), decode z_A+t1*d1+t2*d2.
  Axes near-orthogonal at moderate t (each dial independently
  suppresses its trait). Interference at strong combined t:
  (1,1)=.90/.74 confused middle not mutual amnesia; (1.5,1.5)=
  broad damage .38/.33. Mixing-console model: independent gains
  inside an operating envelope, crosstalk+clipping past it.
  Log: sweep_runs/theta_slider_multi.txt
INFRA: /job/<id>/log returns JSON {text, status, offset} — read
  'text' field; pod had a ~10min dead-egress episode (85KB/s),
  transient not host-level. ensure_pod_ready wait timeout < real
  bootstrap time (~15-20min w/ theta deps) — poll /health manually.
NEXT: scale target (timm ViT/ResNet on CIFAR); LLM-scale trait via
  theta-1B/3B + fact-bank readout; text-conditioned direction
  discovery; manifold saturation mapping; keylink dark-memory
  rerun still queued; iWSP whenever.
