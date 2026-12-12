"""theta_metric.py — does Theta latent distance track eval deltas?

Train MLP A on MNIST. Build damaged variants (gaussian noise at
increasing eps), a seed-B control, and a lightly-retrained variant.
Encode all through Theta; compare latent distance (cosine/L2) to
accuracy drop. If distance ~ f(eval delta), latent is a metric.

  python theta_metric.py --theta weightspacelabs/theta-200M
"""

import argparse
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from theta_probe import (make_mlp, load_mnist, train_mlp, accuracy,
                         embed_lape, rel_err)


def perturb(sd, eps, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for k, v in sd.items():
        if v.is_floating_point() and v.numel():
            n = torch.randn(v.shape, generator=g)
            out[k] = v.cpu() + eps * v.cpu().std() * n
        else:
            out[k] = v
    return out


def flat(enc):
    return torch.cat([t.reshape(-1).float().cpu() for t in enc.latents])


def dists(enc_a, enc_b):
    va, vb = flat(enc_a), flat(enc_b)
    cos = F.cosine_similarity(va, vb, dim=0).item()
    l2 = ((va - vb).norm() / va.norm()).item()
    return cos, l2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", default="weightspacelabs/theta-200M")
    ap.add_argument("--seed2", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    dev = "cuda"

    print("=== train MLP A ===", flush=True)
    x, y, xt, yt = load_mnist(20000)
    xt, yt = xt[:2000], yt[:2000]
    mA = train_mlp(make_mlp(0), x, y, 2)
    sd = {k: v.cpu() for k, v in mA.state_dict().items()}
    accA = accuracy(mA, xt, yt)
    print(f"=== A acc {accA:.3f} ===", flush=True)

    print("=== load theta ===", flush=True)
    from theta import WeightSpacePipeline
    from theta.lape import layer_string
    pipe = WeightSpacePipeline.from_pretrained(a.theta).to(dev)

    strings = {k: layer_string(k, tuple(v.shape))
               for k, v in sd.items() if v.is_floating_point() and v.numel()}
    try:
        pipe.lape_resolver.resolve(sd, None)
        lape = None
        print("=== LAPE from store ===", flush=True)
    except ValueError:
        vecs = embed_lape(mA, list(strings.values()))
        lape = {k: vecs[s] for k, s in strings.items()}
        print("=== LAPE generated ===", flush=True)

    encA = pipe.encode(mA, lape=lape)

    rows = []

    def probe(tag, model):
        acc = accuracy(model, xt, yt)
        enc = pipe.encode(model, lape=lape)
        cos, l2 = dists(encA, enc)
        rows.append({"tag": tag, "acc": round(acc, 4),
                     "acc_drop": round(accA - acc, 4),
                     "cos": round(cos, 5), "l2": round(l2, 4)})
        print(f"=== {tag}: acc {acc:.3f} (drop {accA - acc:+.3f}) "
              f"cos {cos:.4f} l2 {l2:.4f} ===", flush=True)

    # noise damage ladder (weight-space perturbation, not latent)
    for eps in [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]:
        mD = make_mlp(0)
        mD.load_state_dict(perturb(sd, eps))
        mD = mD.to(dev)
        probe(f"noise eps={eps}", mD)

    # controls: different-seed sibling, retrained-on-top A
    mB = train_mlp(make_mlp(a.seed2), x, y, 2)
    probe("sibling seed B", mB)
    mC = train_mlp(make_mlp(0), x, y, 1)
    probe("A +1 extra epoch", mC)

    print("RESULT: " + json.dumps({
        "theta": a.theta, "accA": round(accA, 4), "rows": rows,
        "seconds": round(time.time() - t0, 1)}, indent=1), flush=True)


if __name__ == "__main__":
    main()
