"""theta_probe.py — first Theta (Weight Space Labs) experiments on pod.

Train tiny MLPs on MNIST, encode/decode through Theta, measure
reconstruction error + accuracy drop, then latent-space ops:
interpolation between two differently-seeded nets.

Usage:
  python theta_probe.py --theta weightspacelabs/theta-200M
Deps: pip install wsl-theta (pulls diffusers etc.)
LAPE: bundled store tried first; missing strings are embedded
locally with Qwen/Qwen3-Embedding-8B (--no-embedder to store-only).
"""

import argparse
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_mlp(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(784, 512), nn.ReLU(),
        nn.Linear(512, 256), nn.ReLU(),
        nn.Linear(256, 10),
    ).eval()


def load_mnist(n_train=20000):
    import numpy as np
    from datasets import load_dataset
    try:
        ds = load_dataset("ylecun/mnist")
    except Exception:
        ds = load_dataset("mnist")

    def imgs(split, n):
        return torch.from_numpy(
            np.stack([np.array(im) for im in ds[split]["image"][:n]])
        ).float().reshape(-1, 784) / 255.0
    x = imgs("train", n_train)
    y = torch.tensor(ds["train"]["label"][:n_train])
    xt = imgs("test", len(ds["test"]))
    yt = torch.tensor(ds["test"]["label"])
    return x, y, xt, yt


def train_mlp(model, x, y, epochs=2, bs=256):
    dev = "cuda"
    model = model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(x), device=dev)
        tot = 0.0
        for i in range(0, len(x), bs):
            xb, yb = x[perm[i:i + bs]].to(dev), y[perm[i:i + bs]].to(dev)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        print(f"  epoch {ep}: loss {tot / (len(x) // bs):.3f}", flush=True)
    return model.eval()


def accuracy(model, xt, yt, bs=1000):
    dev = next(model.parameters()).device
    correct = 0
    with torch.no_grad():
        for i in range(0, len(xt), bs):
            pred = model(xt[i:i + bs].to(dev)).argmax(1)
            correct += (pred == yt[i:i + bs].to(dev)).sum().item()
    return correct / len(yt)


def embed_lape(model, missing_strings):
    """Embed missing LAPE strings locally with Qwen3-Embedding-8B."""
    from transformers import AutoModel, AutoTokenizer
    from theta.lape import LAYER_PROMPT
    print(f"=== embedding {len(missing_strings)} LAPE strings "
          f"(Qwen3-Embedding-8B) ===", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-8B")
    em = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-8B",
                                   torch_dtype="auto",
                                   device_map="auto").eval()
    texts = [LAYER_PROMPT + s for s in missing_strings]
    out = {}
    with torch.no_grad():
        for i in range(0, len(texts), 8):
            batch = tok(texts[i:i + 8], padding=True, truncation=True,
                        max_length=512, return_tensors="pt").to(
                            next(em.parameters()).device)
            h = em(**batch).last_hidden_state[:, -1]
            h = F.normalize(h.float(), p=2, dim=1)
            for s, v in zip(missing_strings[i:i + 8], h):
                out[s] = v.cpu()
    del em
    torch.cuda.empty_cache()
    return out


def rel_err(sd_a, sd_b):
    errs = {}
    for k in sd_a:
        a, b = sd_a[k].float(), sd_b[k].float()
        if a.shape == b.shape and a.numel():
            errs[k] = float((a - b).norm() / (a.norm() + 1e-12))
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", default="weightspacelabs/theta-200M")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed2", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    dev = "cuda"

    print("=== train MLP A ===", flush=True)
    x, y, xt, yt = load_mnist(a.n_train)
    xt, yt = xt[:2000], yt[:2000]
    mA = train_mlp(make_mlp(0), x, y, a.epochs)
    accA = accuracy(mA, xt, yt)
    print(f"=== MLP A test acc: {accA:.3f} ===", flush=True)

    print("=== load theta ===", flush=True)
    from theta import WeightSpacePipeline
    from theta.lape import layer_string
    pipe = WeightSpacePipeline.from_pretrained(a.theta).to(dev)

    # LAPE: try store first, generate missing with local embedder
    sd = mA.state_dict()
    strings = {k: layer_string(k, tuple(v.shape))
               for k, v in sd.items() if v.is_floating_point() and v.numel()}
    try:
        pipe.lape_resolver.resolve(sd, None)
        print("=== LAPE resolved fully from store ===", flush=True)
        lape = None
    except ValueError as e:
        print(f"=== LAPE store miss; generating ===", flush=True)
        vecs = embed_lape(mA, list(strings.values()))
        lape = {k: vecs[s] for k, s in strings.items()}

    print("=== encode/decode A ===", flush=True)
    enc = pipe.encode(mA, lape=lape)
    dec = pipe.decode(enc, lape=lape)
    mA2 = make_mlp(0)
    mA2.load_state_dict(dec.state_dict)
    mA2 = mA2.to(dev)
    accR = accuracy(mA2, xt, yt)
    errs = rel_err(sd, dec.state_dict)
    print(f"=== roundtrip acc: {accR:.3f} (was {accA:.3f}) ===", flush=True)

    print("=== train MLP B (different seed) ===", flush=True)
    mB = train_mlp(make_mlp(a.seed2), x, y, a.epochs)
    accB = accuracy(mB, xt, yt)
    encB = pipe.encode(mB, lape=lape)
    print(f"=== MLP B test acc: {accB:.3f} ===", flush=True)

    # latent interpolation A<->B
    interp = {}
    for t in [0.25, 0.5, 0.75]:
        enc_mixed = type(enc)(
            latents=[(1 - t) * la + t * lb
                     for la, lb in zip(enc.latents, encB.latents)],
            state_dict=enc.state_dict)
        decM = pipe.decode(enc_mixed, lape=lape)
        mM = make_mlp(0)
        mM.load_state_dict(decM.state_dict)
        mM = mM.to(dev)
        accM = accuracy(mM, xt, yt)
        interp[t] = round(accM, 4)
        print(f"=== interp t={t}: acc {accM:.3f} ===", flush=True)

    # weight-space interpolation baseline (naive soup for comparison)
    soup = {}
    for t in [0.25, 0.5, 0.75]:
        mS = make_mlp(0)
        ssd = {k: (1 - t) * sd[k] + t * mB.state_dict()[k]
               for k in sd}
        mS.load_state_dict(ssd)
        mS = mS.to(dev)
        soup[t] = round(accuracy(mS, xt, yt), 4)

    print("RESULT: " + json.dumps({
        "theta": a.theta,
        "accA": round(accA, 4), "accB": round(accB, 4),
        "acc_roundtrip": round(accR, 4),
        "rel_err_mean": round(sum(errs.values()) / len(errs), 4),
        "rel_err_max": round(max(errs.values()), 4),
        "latent_interp": interp,
        "weight_soup": soup,
        "seconds": round(time.time() - t0, 1)}, indent=1), flush=True)


if __name__ == "__main__":
    main()
