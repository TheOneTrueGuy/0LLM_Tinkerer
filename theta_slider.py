"""theta_slider.py — trait-direction sliding in Theta latent space.

Train MLP A on all MNIST digits. Fine-tune a copy of A on digits
0-4 only (B = A that "forgot" 5-9, staying in-basin). Direction
d = z_B - z_A is a within-basin *trait direction*. Decode models at
z_A + t*d and measure accuracy on the kept half (0-4) vs the
forgotten half (5-9) separately.

Hypothesis: increasing t drops acc(5-9) toward B's level while
acc(0-4) holds -> a working "trait slider".

Controls: same t-sweep in raw weight space (w_A + t*(w_B - w_A)),
and a random latent direction of matching norm.

  python theta_slider.py --theta weightspacelabs/theta-200M
"""

import argparse
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from theta_probe import (make_mlp, load_mnist, train_mlp, accuracy,
                         embed_lape)

T_VALUES = [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]


def acc_split(model, xt, yt, bs=1000):
    """Return (acc on labels 0-4, acc on labels 5-9)."""
    lo = yt < 5
    return (accuracy(model, xt[lo], yt[lo], bs),
            accuracy(model, xt[~lo], yt[~lo], bs))


def flat(enc):
    return torch.cat([t.reshape(-1).float().cpu() for t in enc.latents])


def decode_at(pipe, encA, direction, t, lape):
    enc_t = type(encA)(
        latents=[la + t * d for la, d in zip(encA.latents, direction)],
        state_dict=encA.state_dict)
    dec = pipe.decode(enc_t, lape=lape)
    m = make_mlp(0)
    m.load_state_dict(dec.state_dict)
    return m.to("cuda")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", default="weightspacelabs/theta-200M")
    ap.add_argument("--relearn", action="store_true",
                    help="dark-knowledge probe: measure 5-9 relearning "
                         "speed on slider models vs scratch/zeroed-head")
    ap.add_argument("--multi", action="store_true",
                    help="two-trait composition: add a second "
                         "(forget-0-4) direction, sweep (t1, t2) grid")
    a = ap.parse_args()
    t0 = time.time()
    dev = "cuda"

    print("=== train MLP A (all digits) ===", flush=True)
    x, y, xt, yt = load_mnist(20000)
    xt, yt = xt[:2000], yt[:2000]
    mA = train_mlp(make_mlp(0), x, y, 2)
    sdA = {k: v.cpu().clone() for k, v in mA.state_dict().items()}
    loA, hiA = acc_split(mA, xt, yt)
    print(f"=== A: acc(0-4) {loA:.3f}  acc(5-9) {hiA:.3f} ===", flush=True)

    print("=== train trait donor B (fine-tune A on digits 0-4) ===",
          flush=True)
    mB = make_mlp(0)
    mB.load_state_dict(sdA)
    keep = y < 5
    mB = train_mlp(mB, x[keep], y[keep], 1)
    loB, hiB = acc_split(mB, xt, yt)
    print(f"=== B: acc(0-4) {loB:.3f}  acc(5-9) {hiB:.3f} ===", flush=True)

    print("=== load theta ===", flush=True)
    from theta import WeightSpacePipeline
    from theta.lape import layer_string
    pipe = WeightSpacePipeline.from_pretrained(a.theta).to(dev)

    strings = {k: layer_string(k, tuple(v.shape))
               for k, v in sdA.items()
               if v.is_floating_point() and v.numel()}
    try:
        pipe.lape_resolver.resolve(sdA, None)
        lape = None
        print("=== LAPE from store ===", flush=True)
    except ValueError:
        vecs = embed_lape(mA, list(strings.values()))
        lape = {k: vecs[s] for k, s in strings.items()}
        print("=== LAPE generated ===", flush=True)

    encA = pipe.encode(mA, lape=lape)
    encB = pipe.encode(mB, lape=lape)

    # trait direction in latent space + random-direction control
    direction = [lb - la for la, lb in zip(encA.latents, encB.latents)]
    g = torch.Generator().manual_seed(0)
    rand_dir = []
    for d in direction:
        r = torch.randn(d.shape, generator=g).to(d.device)
        rand_dir.append(r * (d.norm() / r.norm().clamp_min(1e-12)))
    sdB = {k: v.cpu() for k, v in mB.state_dict().items()}
    wd = {k: sdB[k].float() - sdA[k].float() for k in sdA}

    def probe_latent(tag, direction, t):
        m = decode_at(pipe, encA, direction, t, lape)
        lo, hi = acc_split(m, xt, yt)
        print(f"=== {tag} t={t}: acc(0-4) {lo:.3f}  acc(5-9) {hi:.3f} "
              f"===", flush=True)
        return {"t": t, "acc_lo": round(lo, 4), "acc_hi": round(hi, 4)}

    rows_latent = [probe_latent("latent-slide", direction, t)
                   for t in T_VALUES]

    rows_weight = []
    for t in T_VALUES:
        m = make_mlp(0)
        m.load_state_dict(
            {k: (sdA[k].float() + t * wd[k]).to(sdA[k].dtype)
             for k in sdA})
        m = m.to(dev)
        lo, hi = acc_split(m, xt, yt)
        rows_weight.append({"t": t, "acc_lo": round(lo, 4),
                            "acc_hi": round(hi, 4)})
        print(f"=== weight-slide t={t}: acc(0-4) {lo:.3f}  "
              f"acc(5-9) {hi:.3f} ===", flush=True)

    rows_rand = [probe_latent("latent-rand", rand_dir, t)
                 for t in [0.5, 1.0]]

    # --- dark-knowledge probe: relearning speed on the "forgotten" ---
    # half. If the slider erased the trait, relearning 5-9 should be
    # as slow as learning from scratch; if it merely suppressed it
    # ("dark knowledge"), recovery should be near-instant.
    if a.relearn:
        hi = y >= 5
        x_hi, y_hi = x[hi][:3000], y[hi][:3000]
        cps = [0, 250, 500, 1000, 2000, 3000]

        def relearn_curve(tag, model):
            model = model.to(dev).train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            curve = {}
            seen = 0
            for cp in cps:
                lo_c, hi_c = acc_split(model, xt, yt)
                curve[cp] = {"lo": round(lo_c, 4), "hi": round(hi_c, 4)}
                while seen < cp:
                    xb = x_hi[seen:seen + 64].to(dev)
                    yb = y_hi[seen:seen + 64].to(dev)
                    loss = F.cross_entropy(model(xb), yb)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    seen += len(xb)
            print(f"=== relearn {tag}: {curve} ===", flush=True)
            return curve

        relearn = {}
        for t in [1.0, 1.5]:
            m_t = decode_at(pipe, encA, direction, t, lape)
            relearn[f"slider t={t}"] = relearn_curve(f"slider t={t}", m_t)
        m_scratch = make_mlp(7)
        relearn["scratch"] = relearn_curve("scratch", m_scratch)
        m_dead = make_mlp(0)
        sd_dead = {k: v.clone() for k, v in sdA.items()}
        sd_dead["4.weight"][5:] = 0.0
        sd_dead["4.bias"][5:] = 0.0
        m_dead.load_state_dict(sd_dead)
        relearn["zeroed-head A"] = relearn_curve("zeroed-head", m_dead)
    else:
        relearn = None

    # --- multi-trait composition: second independent direction ---
    # C = A fine-tuned on 5-9 only (forgets 0-4). d2 = z_C - z_A.
    # Decode on a (t1, t2) grid: do the two trait sliders compose?
    if a.multi:
        print("=== train trait donor C (fine-tune A on 5-9) ===",
              flush=True)
        mC = make_mlp(0)
        mC.load_state_dict(sdA)
        mC = train_mlp(mC, x[~keep], y[~keep], 1)
        loC, hiC = acc_split(mC, xt, yt)
        print(f"=== C: acc(0-4) {loC:.3f}  acc(5-9) {hiC:.3f} ===",
              flush=True)
        encC = pipe.encode(mC, lape=lape)
        d2 = [lc - la for la, lc in zip(encA.latents, encC.latents)]

        multi = []
        for t1 in [0.0, 0.5, 1.0, 1.5]:
            for t2 in [0.0, 0.5, 1.0, 1.5]:
                enc_t = type(encA)(
                    latents=[la + t1 * da + t2 * dc
                             for la, da, dc in zip(
                                 encA.latents, direction, d2)],
                    state_dict=encA.state_dict)
                dec = pipe.decode(enc_t, lape=lape)
                m = make_mlp(0)
                m.load_state_dict(dec.state_dict)
                m = m.to(dev)
                lo, hi = acc_split(m, xt, yt)
                multi.append({"t1": t1, "t2": t2,
                              "acc_lo": round(lo, 4),
                              "acc_hi": round(hi, 4)})
                print(f"=== multi t1={t1} t2={t2}: acc(0-4) {lo:.3f}  "
                      f"acc(5-9) {hi:.3f} ===", flush=True)
    else:
        multi = None

    print("RESULT: " + json.dumps({
        "theta": a.theta,
        "A": {"lo": round(loA, 4), "hi": round(hiA, 4)},
        "B": {"lo": round(loB, 4), "hi": round(hiB, 4)},
        "latent_slide": rows_latent,
        "weight_slide": rows_weight,
        "latent_rand": rows_rand,
        "relearn": relearn,
        "multi": multi,
        "seconds": round(time.time() - t0, 1)}, indent=1), flush=True)


if __name__ == "__main__":
    main()
