"""Directed damage: ablate neurons that contribute most to WRONG answers.

Instead of shuffling or noising weights uniformly, rank every MLP neuron
by gradient attribution on examples the model gets wrong — a_i *
dL/da_i where L = logp(picked_wrong) - logp(gold) — then zero the top-k%
positive contributors. Hypothesis: damage aimed at harmful structure is
easier for repair to absorb (or may itself improve the model).

Uses the benchmark TRAIN split for attribution so held-out eval stays
clean, same convention as train.py.

Usage on pod:
    python -u directed_damage.py --base Qwen/Qwen2.5-0.5B \
        --out directed_qwen --dataset arc_easy --topk 0.01 --eval
"""

import argparse
import json
import time

import torch

import eval_registry
from eval_probe import LETTERS


def mc_prompt(p):
    lines = [f"Question: {p['q']}"]
    lines += [f"{LETTERS[i]}) {c}" for i, c in enumerate(p["choices"])]
    lines.append("Answer:")
    return "\n".join(lines)


def load_train_probes(name, n, seed):
    """Same as train.py: benchmark preset -> probe dicts, TRAIN split."""
    import random
    from datasets import load_dataset
    base, _, _ = name.partition(":")
    spec = eval_registry._BENCHMARKS.get(base)
    if spec is None:
        raise ValueError(f"unknown dataset {name!r}")
    ds_name, config, _, conv = spec
    ds = load_dataset(ds_name, config.replace("{subset}", "") or None,
                      split="train")
    rng = random.Random(seed)
    probes = [p for item in ds
              if (p := conv(item)) and 2 <= len(p["choices"]) <= 4]
    return rng.sample(probes, min(n, len(probes)))


def neuron_attribution(model, tok, probes, opt_ids, batch_size=4):
    """Score every MLP neuron by signed contribution to the error margin.

    Registers a pre-hook on each layer's down_proj that retain_grad()s its
    input (the post-activation neuron vector). Backward on the summed
    error margin over wrong-answer examples; attribution_i = a_i*grad_i,
    summed over positions and examples. Returns {layer: tensor[inter]}.
    """
    from neuron_explorer import NeuronExplorer
    ex = NeuronExplorer(model, tok)
    n_layers = ex.num_layers()
    dev = next(model.parameters()).device

    acts = {}
    handles = []
    for L in range(n_layers):
        _, mod = ex.find_down_proj(L)
        def mk_hook(l):
            def pre_hook(m, args):
                inp = args[0]
                inp.retain_grad()
                acts[l] = inp
            return pre_hook
        handles.append(mod.register_forward_pre_hook(mk_hook(L)))

    attr = {L: torch.zeros(ex.intermediate_size(L)) for L in range(n_layers)}
    n_wrong = 0
    try:
        for s in range(0, len(probes), batch_size):
            batch = probes[s:s + batch_size]
            ids = tok([mc_prompt(p) for p in batch], return_tensors="pt",
                      padding=True).to(dev)
            logits = model(**ids).logits[:, -1].float().log_softmax(-1)
            picked = logits[:, opt_ids].argmax(-1)
            loss = 0.0
            for j, p in enumerate(batch):
                gold = p["a"]
                if int(picked[j]) != gold:
                    n_wrong += 1
                    loss = loss + logits[j, opt_ids[int(picked[j])]] \
                                  - logits[j, opt_ids[gold]]
            if not torch.is_tensor(loss):
                continue
            model.zero_grad(set_to_none=True)
            loss.backward()
            for L in range(n_layers):
                a, g = acts[L], acts[L].grad
                attr[L] += (a * g).float().sum(dim=(0, 1)).cpu()
            acts.clear()
    finally:
        for h in handles:
            h.remove()
    return attr, n_wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="arc_easy")
    ap.add_argument("--n", type=int, default=400,
                    help="train-split examples for attribution")
    ap.add_argument("--topk", type=float, default=0.01,
                    help="fraction of neurons (per layer) to ablate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype="auto")
    m.eval()

    probes = load_train_probes(a.dataset, a.n, a.seed)
    print(f"=== attribution set: {len(probes)} train examples ===",
          flush=True)
    opt_ids = [tok(f" {L}", add_special_tokens=False).input_ids[0]
               for L in LETTERS]

    attr, n_wrong = neuron_attribution(m, tok, probes, opt_ids)
    print(f"=== {n_wrong}/{len(probes)} wrong examples "
          f"(attribution pool) ===", flush=True)

    from neuron_explorer import NeuronExplorer
    ex = NeuronExplorer(m, tok)
    n_ablated = 0
    for L in range(ex.num_layers()):
        _, mod = ex.find_down_proj(L)
        k = max(1, int(attr[L].numel() * a.topk))
        top = attr[L].topk(k).indices
        top = top[attr[L][top] > 0]  # only positive (harmful) contributors
        with torch.no_grad():
            mod.weight.data[:, top] = 0.0  # write columns -> kills output
        n_ablated += len(top)
    print(f"=== ablated {n_ablated} neurons "
          f"({a.topk:.2%}/layer cap, positive-attr only) ===", flush=True)

    metrics = {}
    if a.eval:
        r = eval_registry.run_eval(
            "benchmark", m, tok, label="directed",
            cfg={"name": "arc_easy", "n": 100, "seed": 0},
            guard="perplexity")
        metrics = {"damaged_acc": r["mc_acc"], "damaged_ppl": r["guard_ppl"]}
        print(f"=== sanity: acc={r['mc_acc']:.3f} "
              f"ppl={r['guard_ppl']:.1f} ===", flush=True)

    m.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("=== save: directed-damaged checkpoint ===", flush=True)
    print("RESULT: " + json.dumps({
        "out": a.out, "dataset": a.dataset, "n_attr": len(probes),
        "n_wrong": n_wrong, "topk": a.topk, "n_ablated": n_ablated,
        "seed": a.seed, "seconds": round(time.time() - t0, 1),
        **metrics}), flush=True)


if __name__ == "__main__":
    main()
