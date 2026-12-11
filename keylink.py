"""Plato's Key — rotation+scale link between two frozen LLMs' hidden states.

Reimplements the map from Cheng, Liu, Yau & Re (Hazy Research, Nov 2026):
    z_B = mu_B + s * R (z_A - mu_A)
    R = U V^T from thin SVD of  ZB~ ZA~^T  (centered state matrices)
    s = ||ZB~||_F / ||ZA~||_F  (match the recipient's spread)
One SVD per (donor layer, recipient layer) pair — closed form, no training.

Swap demo: donor's "key" (hidden state at the last subject token, early
layers) is rotated into the recipient's space and written over the
recipient's own key; the recipient's later layers then retrieve the
DONOR's fact. Transfer accuracy = fraction of swaps producing the
donor's answer.

Stages (--stage):
    recall  which facts each model answers on its own (greedy)
    fit     extract corpus + key states, fit maps for the layer grid
    swap    grid-search (lA, lB) on validation facts, test transfer acc
    all     recall + fit + swap in one run

Usage on pod:
    python -u keylink.py --donor Qwen/Qwen2.5-0.5B \
        --recipient Qwen/Qwen2.5-1.5B --stage all
"""

import argparse
import json
import random
import time

import torch
import torch.nn.functional as F


# ---------------- model plumbing ----------------

def block_stack(model):
    """Repeating decoder-block ModuleList (same finder as neuron_explorer)."""
    best = None
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.ModuleList) or len(mod) < 2:
            continue
        if len({type(m) for m in mod}) != 1:
            continue
        if best is None or len(mod) > best[0]:
            best = (len(mod), mod)
    if best is None:
        raise RuntimeError("no repeating decoder block stack found")
    return best[1]


def num_layers(model):
    return len(block_stack(model))


def _states_at_positions(model, ids, layer, pos_idx):
    """Hidden states out of block `layer` at token positions pos_idx."""
    stack = block_stack(model)
    cap = {}

    def hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        cap["h"] = h

    handle = stack[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(input_ids=ids)
    finally:
        handle.remove()
    h = cap["h"]
    rows = torch.stack([h[b, p] for b, p in enumerate(pos_idx)])
    return rows.float().cpu()


def last_token_states(model, tok, texts, layer, batch=8):
    """[n,d] states at each text's last token (right-padded batch)."""
    dev = next(model.parameters()).device
    out = []
    for s in range(0, len(texts), batch):
        enc = tok(texts[s:s + batch], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        pos = enc["attention_mask"].sum(-1) - 1
        out.append(_states_at_positions(model, enc["input_ids"], layer,
                                        pos.tolist()))
    return torch.cat(out)


def key_state(model, tok, prefix, subject, suffix, layer):
    """Hidden state at the subject's LAST token inside prompt.

    Uses offset_mapping (fast tokenizer) to find subject's char span."""
    prompt = f"{prefix}{subject}{suffix}"
    dev = next(model.parameters()).device
    enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True,
              add_special_tokens=False)
    offs = enc["offset_mapping"]
    offs = offs.tolist() if hasattr(offs, "tolist") else offs
    offs = offs[0] if offs and isinstance(offs[0][0], (list, tuple)) else offs
    s0, s1 = len(prefix), len(prefix) + len(subject)
    span = [i for i, (a, b) in enumerate(offs)
            if a < s1 and b > s0 and b > a]
    if not span:
        raise ValueError(f"subject {subject!r} not found in tokenization")
    pos = span[-1]
    ids = enc["input_ids"].to(dev)
    return _states_at_positions(model, ids, layer, [pos])[0]


# ---------------- Procrustes map ----------------

def fit_map(ZA, ZB):
    """Z*: [n, d] paired states. Returns (R[dA,dB], s, muA, muB)."""
    muA, muB = ZA.mean(0), ZB.mean(0)
    A = (ZA - muA).float()
    B = (ZB - muB).float()
    M = A.T @ B  # dA x dB
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    s = B.norm() / (A.norm() + 1e-8)
    return R, float(s), muA, muB


def apply_map(z, R, s, muA, muB):
    return muB + s * (z.float().cpu() - muA) @ R


def fit_map_pca(ZA, ZB, k):
    """PCA-compressed Procrustes: project both spaces to top-k PCs,
    fit rotation there, decode back through B's basis."""
    muA, muB = ZA.mean(0), ZB.mean(0)
    A = (ZA - muA).float()
    B = (ZB - muB).float()
    _, _, Va = torch.linalg.svd(A, full_matrices=False)
    _, _, Vb = torch.linalg.svd(B, full_matrices=False)
    PA = Va[:k].T          # dA x k
    PB = Vb[:k].T          # dB x k
    Ac, Bc = A @ PA, B @ PB
    M = Ac.T @ Bc
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    Rk = U @ Vt
    s = Bc.norm() / (Ac.norm() + 1e-8)
    return PA, PB, Rk, float(s), muA, muB


def apply_map_pca(z, PA, PB, Rk, s, muA, muB):
    return muB + s * ((z.float().cpu() - muA) @ PA @ Rk) @ PB.T


# ---------------- fact bank ----------------

def load_facts(path):
    facts = json.load(open(path, encoding="utf-8"))
    return [f for f in facts
            if all(k in f for k in ("prefix", "subject", "suffix", "answer"))]


def gen_answer(model, tok, text, ntok=6):
    dev = next(model.parameters()).device
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=ntok, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def norm_ans(t):
    return t.strip().lower().lstrip()


def recall_filter(model, tok, facts, tag):
    """Facts the model itself answers correctly (greedy)."""
    kept = []
    for f in facts:
        if norm_ans(gen_answer(model, tok, f["prefix"] + f["subject"] + f["suffix"])) \
                .startswith(norm_ans(f["answer"])):
            kept.append(f)
    print(f"=== recall {tag}: {len(kept)}/{len(facts)} ===", flush=True)
    return kept


def swap_generate(model, tok, prompt, layer, pos, new_state, ntok=8):
    """Generate with hidden state at (layer,pos) overwritten."""
    stack = block_stack(model)
    dev = next(model.parameters()).device

    def hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] <= pos:  # KV-cached decode steps have seq_len 1
            return out
        h = h.clone()
        h[0, pos] = new_state.to(h.device, h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    handle = stack[layer].register_forward_hook(hook)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    try:
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=ntok, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
    finally:
        handle.remove()
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def subject_pos(tok, prefix, subject, suffix):
    enc = tok(f"{prefix}{subject}{suffix}", return_offsets_mapping=True,
              add_special_tokens=False)
    offs = enc["offset_mapping"]
    offs = offs.tolist() if hasattr(offs, "tolist") else offs
    offs = offs[0] if offs and isinstance(offs[0][0], (list, tuple)) else offs
    s0, s1 = len(prefix), len(prefix) + len(subject)
    span = [i for i, (a, b) in enumerate(offs) if a < s1 and b > s0 and b > a]
    return span[-1]


# ---------------- stages ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", required=True)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--facts", default="keylink_facts.json")
    ap.add_argument("--stage", default="all",
                    choices=["recall", "fit", "swap", "all"])
    ap.add_argument("--layers", default="4,6,8,10",
                    help="grid of layers (clamped to each model's depth)")
    ap.add_argument("--n-fit", type=int, default=3000,
                    help="corpus positions for map fit")
    ap.add_argument("--n-val", type=int, default=25)
    ap.add_argument("--n-test", type=int, default=35)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pca", default="",
                    help="comma list of PCA ranks to test on best pair")
    ap.add_argument("--per-fact", action="store_true",
                    help="log hit/miss per test fact at best pair")
    ap.add_argument("--chain", default="",
                    help="third model: chain A->B->C rotation maps")
    ap.add_argument("--out", default="keylink_map.pt")
    a = ap.parse_args()

    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"=== load {a.donor} ===", flush=True)
    tokA = AutoTokenizer.from_pretrained(a.donor)
    tokA.padding_side = "right"
    mA = AutoModelForCausalLM.from_pretrained(
        a.donor, torch_dtype="auto", device_map="auto").eval()
    print(f"=== load {a.recipient} ===", flush=True)
    tokB = AutoTokenizer.from_pretrained(a.recipient)
    tokB.padding_side = "right"
    mB = AutoModelForCausalLM.from_pretrained(
        a.recipient, torch_dtype="auto", device_map="auto").eval()
    print(f"=== layers: {num_layers(mA)} donor, {num_layers(mB)} recip ===",
          flush=True)

    facts = load_facts(a.facts)
    rng = random.Random(a.seed)

    # ---- recall filter: facts BOTH models get right on their own ----
    keptA = recall_filter(mA, tokA, facts, "donor")
    both = recall_filter(mB, tokB, keptA, "recipient")
    # dark set: donor recalls, recipient does NOT
    both_subj = {(f["prefix"], f["subject"]) for f in both}
    dark = [f for f in keptA
            if (f["prefix"], f["subject"]) not in both_subj]
    rng.shuffle(both)
    val, test = both[:a.n_val], both[a.n_val:a.n_val + a.n_test]
    print(f"=== shared-recall facts: {len(both)} "
          f"(val {len(val)}, test {len(test)}), dark {len(dark)} ===",
          flush=True)

    if a.stage == "recall":
        print("RESULT: " + json.dumps({"both_recall": len(both)}), flush=True)
        return

    layers = [int(x) for x in a.layers.split(",")]
    layersA = [l for l in layers if l < num_layers(mA)]
    layersB = [l for l in layers if l < num_layers(mB)]

    # ---- fit: paired states at shared corpus positions ----
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    lines = [l["text"] for l in ds if len(l["text"].split()) > 20]
    rng.shuffle(lines)
    chunk = " ".join(lines[:80])

    import bisect

    def tok_at(offs, starts, p):
        i = bisect.bisect_right(starts, p) - 1
        if i < 0:
            return -1
        s, e = offs[i]
        return i if s <= p < e and e > s else -1

    same_tok = tokA.get_vocab() == tokB.get_vocab()
    if same_tok:
        # same tokenizer -> token positions trivially align
        encA = tokA(chunk, add_special_tokens=False,
                    return_offsets_mapping=True)
        ids = torch.tensor(encA["input_ids"])
        idsB = ids
        offA = encA["offset_mapping"]
        offA = offA[0] if offA and isinstance(offA[0][0], (list, tuple)) \
            else offA
        n_pos = min(a.n_fit, ids.numel())
        posA = sorted(rng.sample(range(ids.numel()), n_pos))
        posB = posA
        pair_chars = [offA[p][0] for p in posA]
        print(f"=== fit: {n_pos} shared positions (same tok) ===",
              flush=True)
    else:
        # different tokenizers -> align by CHARACTER offset:
        # pick char positions, take the token covering each in both
        encA = tokA(chunk, add_special_tokens=False,
                    return_offsets_mapping=True)
        encB = tokB(chunk, add_special_tokens=False,
                    return_offsets_mapping=True)
        ids = encA["input_ids"]
        ids = ids[0] if ids and isinstance(ids[0], list) else ids
        idsB = encB["input_ids"]
        idsB = idsB[0] if idsB and isinstance(idsB[0], list) else idsB
        offA = encA["offset_mapping"]
        offA = offA[0] if offA and isinstance(offA[0][0], (list, tuple)) \
            else offA
        offB = encB["offset_mapping"]
        offB = offB[0] if offB and isinstance(offB[0][0], (list, tuple)) \
            else offB
        ids = torch.tensor(ids)
        idsB = torch.tensor(idsB)

        startsA = [s for s, _ in offA]
        startsB = [s for s, _ in offB]
        cands = rng.sample(range(len(chunk)),
                           min(len(chunk), a.n_fit * 4))
        pairs, seen = [], set()
        for p in cands:
            iA, iB = tok_at(offA, startsA, p), tok_at(offB, startsB, p)
            if iA >= 0 and iB >= 0 and (iA, iB) not in seen:
                seen.add((iA, iB))
                pairs.append((iA, iB, p))
            if len(pairs) >= a.n_fit:
                break
        n_pos = len(pairs)
        posA = [p[0] for p in pairs]
        posB = [p[1] for p in pairs]
        pair_chars = [p[2] for p in pairs]
        print(f"=== fit: {n_pos} char-aligned positions (cross-tok) "
              f"===", flush=True)

    ZA, ZB = {}, {}
    devA = next(mA.parameters()).device
    devB = next(mB.parameters()).device
    for L in layersA:
        st = block_stack(mA)
        cap = {}
        h = st[L].register_forward_hook(
            lambda m, ar, o: cap.setdefault("h", o[0] if isinstance(o, tuple) else o))
        with torch.no_grad():
            mA(input_ids=ids.unsqueeze(0).to(devA))
        h.remove()
        ZA[L] = cap["h"][0, torch.tensor(posA)].float().cpu()
    for L in layersB:
        st = block_stack(mB)
        cap = {}
        h = st[L].register_forward_hook(
            lambda m, ar, o: cap.setdefault("h", o[0] if isinstance(o, tuple) else o))
        with torch.no_grad():
            mB(input_ids=idsB.unsqueeze(0).to(devB))
        h.remove()
        ZB[L] = cap["h"][0, torch.tensor(posB)].float().cpu()

    maps = {}
    for lA in layersA:
        for lB in layersB:
            maps[(lA, lB)] = fit_map(ZA[lA], ZB[lB])
    print(f"=== fitted {len(maps)} maps ===", flush=True)
    if a.stage == "fit":
        torch.save({"maps": maps, "layersA": layersA, "layersB": layersB}, a.out)
        print("RESULT: " + json.dumps({"out": a.out, "n_maps": len(maps)}), flush=True)
        return

    # ---- swap: grid on val, test on best ----
    def transfer(facts_sub, lA, lB, mode="rotated"):
        R, s, muA, muB = maps[(lA, lB)]
        hits = hits_l = 0
        for f in facts_sub:
            z = key_state(mA, tokA, f["prefix"], f["subject"], f["suffix"], lA)
            if mode in ("rotated", "dark"):
                z2 = apply_map(z, R, s, muA, muB)
            elif mode == "selfswap":
                z2 = key_state(mB, tokB, f["prefix"], f["subject"],
                               f["suffix"], lB)
            elif mode == "random":
                g = torch.Generator().manual_seed(1)
                Q, _ = torch.linalg.qr(
                    torch.randn(muB.shape[0], z.shape[0], generator=g))
                z2 = muB + s * (z - muA) @ Q.T
            if mode == "dark":
                # inject donor's key for THIS fact into recipient's own
                # (failed) prompt — does the answer surface?
                pf, tgt, sf = f["prefix"], f["subject"], f["suffix"]
            else:
                others = [t for t in facts_sub
                          if t is not f and t["prefix"] == f["prefix"]]
                if not others:
                    continue
                other = rng.choice(others)
                pf, tgt, sf = (other["prefix"], other["subject"],
                               other["suffix"])
            prompt = pf + tgt + sf
            pos = subject_pos(tokB, pf, tgt, sf)
            out = norm_ans(swap_generate(mB, tokB, prompt, lB, pos, z2))
            hit = out.startswith(norm_ans(f["answer"]))
            first3 = "\n".join(out.split("\n")[:3])
            hit_l = norm_ans(f["answer"]) in first3
            if mode == "rotated" and a.per_fact:
                print(f"    FACT {int(hit)}/{int(hit_l)} "
                      f"[{f['prefix'].strip()}] "
                      f"{f['subject']!r}->{f['answer']!r} got {out!r}",
                      flush=True)
            hits += hit
            hits_l += hit_l
        return hits / max(1, len(facts_sub)), hits_l / max(1, len(facts_sub))

    # NOTE on metric: swap donor fact's key into ANOTHER fact's prompt —
    # recipient should produce the DONOR fact's answer. This matches the
    # blog's "France key at Germany position" demo.
    grid = []
    for lA in layersA:
        for lB in layersB:
            acc, acc_l = transfer(val, lA, lB)
            grid.append({"lA": lA, "lB": lB, "val_acc": round(acc, 4)})
            print(f"=== val lA={lA} lB={lB}: {acc:.3f}/{acc_l:.3f} ===",
                  flush=True)
    best = max(grid, key=lambda r: r["val_acc"])
    print(f"=== best pair {best} ===", flush=True)

    test_acc, test_len = transfer(test, best["lA"], best["lB"])
    self_acc, self_len = transfer(test, best["lA"], best["lB"],
                                  mode="selfswap")
    rand_acc, rand_len = transfer(test, best["lA"], best["lB"],
                                  mode="random")

    dark_acc = dark_len = 0.0
    if dark:
        dark_acc, dark_len = transfer(dark, best["lA"], best["lB"],
                                      mode="dark")
        print(f"=== dark-memory unlock: {dark_acc:.3f}/{dark_len:.3f} "
              f"(n={len(dark)}) ===", flush=True)

    pca_results = {}
    if a.pca:
        def transfer_pca(facts_sub, lA, lB, k):
            PA, PB, Rk, sk, muA, muB = fit_map_pca(ZA[lA], ZB[lB], k)
            hits = hits_l = 0
            for f in facts_sub:
                z = key_state(mA, tokA, f["prefix"], f["subject"],
                              f["suffix"], lA)
                z2 = apply_map_pca(z, PA, PB, Rk, sk, muA, muB)
                others = [t for t in facts_sub
                          if t is not f and t["prefix"] == f["prefix"]]
                if not others:
                    continue
                other = rng.choice(others)
                tgt = other["subject"]
                prompt = other["prefix"] + tgt + other["suffix"]
                pos = subject_pos(tokB, other["prefix"], tgt,
                                  other["suffix"])
                out = norm_ans(swap_generate(mB, tokB, prompt, lB,
                                             pos, z2))
                hits += out.startswith(norm_ans(f["answer"]))
                hits_l += norm_ans(f["answer"]) in \
                    "\n".join(out.split("\n")[:3])
            return hits / max(1, len(facts_sub)), \
                hits_l / max(1, len(facts_sub))
        for k in [int(x) for x in a.pca.split(",")]:
            acc, acc_l = transfer_pca(test, best["lA"], best["lB"], k)
            pca_results[k] = [round(acc, 4), round(acc_l, 4)]
            print(f"=== pca k={k} test: {acc:.3f}/{acc_l:.3f} ===",
                  flush=True)

    chain_results = {}
    if a.chain:
        print(f"=== load chain {a.chain} ===", flush=True)
        tokC = AutoTokenizer.from_pretrained(a.chain)
        tokC.padding_side = "right"
        mC = AutoModelForCausalLM.from_pretrained(
            a.chain, torch_dtype="auto", device_map="auto").eval()
        layersC = [l for l in layersA if l < num_layers(mC)]
        test_c = recall_filter(mC, tokC, test, "chainC")
        if test_c:
            devC = next(mC.parameters()).device
            if tokC.get_vocab() == tokA.get_vocab():
                idsC, posC = ids, posA
            else:
                encC = tokC(chunk, add_special_tokens=False,
                            return_offsets_mapping=True)
                idsC = torch.tensor(encC["input_ids"])
                offC = encC["offset_mapping"]
                offC = offC[0] if offC and \
                    isinstance(offC[0][0], (list, tuple)) else offC
                startsC = [s for s, _ in offC]
                posC = [tok_at(offC, startsC, p) for p in pair_chars]
                keep = [i for i, t in enumerate(posC) if t >= 0]
                posC = [posC[i] for i in keep]
                keep_idx = torch.tensor(keep)
                print(f"=== chain: {len(posC)}/{n_pos} positions "
                      f"re-aligned to C ===", flush=True)
            ZC = {}
            for L in layersC:
                st = block_stack(mC)
                cap = {}
                h = st[L].register_forward_hook(
                    lambda m, ar, o: cap.setdefault(
                        "h", o[0] if isinstance(o, tuple) else o))
                with torch.no_grad():
                    mC(input_ids=idsC.unsqueeze(0).to(devC))
                h.remove()
                ZC[L] = cap["h"][0, torch.tensor(posC)].float().cpu()
            lB_best = best["lB"]
            ZB_c = ZB[lB_best]
            if tokC.get_vocab() != tokA.get_vocab():
                ZB_c = ZB_c[keep_idx]
            for lC in layersC:
                R2, s2, muB2, muC = fit_map(ZB_c, ZC[lC])
                hits = hits_l = 0
                for f in test_c:
                    z = key_state(mA, tokA, f["prefix"], f["subject"],
                                  f["suffix"], best["lA"])
                    zb = apply_map(z, *maps[(best["lA"], lB_best)])
                    zc = muC + s2 * (zb - muB2) @ R2
                    others = [t for t in test_c
                              if t is not f
                              and t["prefix"] == f["prefix"]]
                    if not others:
                        continue
                    other = rng.choice(others)
                    tgt = other["subject"]
                    prompt = (other["prefix"] + tgt + other["suffix"])
                    p2 = subject_pos(tokC, other["prefix"], tgt,
                                     other["suffix"])
                    out = norm_ans(swap_generate(mC, tokC, prompt,
                                                 lC, p2, zc))
                    hits += out.startswith(norm_ans(f["answer"]))
                    hits_l += norm_ans(f["answer"]) in \
                        "\n".join(out.split("\n")[:3])
                n = max(1, len(test_c))
                chain_results[lC] = [round(hits/n, 4), round(hits_l/n, 4)]
                print(f"=== chain lC={lC}: {hits/n:.3f}/{hits_l/n:.3f} "
                      f"(n={len(test_c)}) ===", flush=True)

    print("RESULT: " + json.dumps({
        "donor": a.donor, "recipient": a.recipient,
        "chain": a.chain or None,
        "both_recall": len(both), "n_fit": n_pos,
        "best_pair": best, "grid": grid,
        "test_transfer": [round(test_acc, 4), round(test_len, 4)],
        "self_swap": [round(self_acc, 4), round(self_len, 4)],
        "random_rot": [round(rand_acc, 4), round(rand_len, 4)],
        "dark_unlock": [round(dark_acc, 4), round(dark_len, 4)],
        "n_dark": len(dark),
        "pca_test": pca_results,
        "chain_test": chain_results,
        "seconds": round(time.time() - t0, 1)}, indent=1), flush=True)


if __name__ == "__main__":
    main()
