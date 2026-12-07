"""Train the pip classifier on straightened half-tile crops."""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from vision.halves import HalfNet, to_tensor

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=14)
ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
ap.add_argument("--extra", nargs="*", default=[], help="more crop sets: paths with {split} in them, e.g. data/synth_hard/halves_far_{split}.npz")
ap.add_argument("--out", default="runs/halves.pt")
a = ap.parse_args()


def load(split):
    sets = [np.load(p.format(split=split)) for p in ["data/synth/halves_{split}.npz", *a.extra]]
    sizes = [len(d["values"]) for d in sets]
    print(split, "crops per set:", sizes, flush=True)
    return (np.concatenate([d["crops"] for d in sets]),
            torch.from_numpy(np.concatenate([d["values"] for d in sets]).astype(np.int64)), sizes)


def augment(x: torch.Tensor) -> torch.Tensor:
    k = int(torch.randint(0, 4, (1,)))
    x = torch.rot90(x, k, (2, 3))
    if torch.rand(1) < 0.5:
        x = torch.flip(x, (3,))
    n = x.shape[0]
    gain = 1 + 0.3 * (torch.rand(n, 1, 1, 1, device=x.device) - 0.5)
    chan = 1 + 0.2 * (torch.rand(n, 3, 1, 1, device=x.device) - 0.5)
    invert = (torch.rand(n, 1, 1, 1, device=x.device) < 0.1).float()   # light-on-dark <-> dark-on-light
    x = x * gain * chan
    return x * (1 - 2 * invert)


xtr, ytr, _ = load("train")
xva, yva, val_sizes = load("val")
net = HalfNet().to(a.device)
opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
steps = a.epochs * (len(ytr) // 256)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.03)
xva_t = to_tensor(xva)
best = 0.0
for ep in range(a.epochs):
    net.train()
    t = time.time()
    perm = torch.randperm(len(ytr))
    for i in range(0, len(perm) - 255, 256):
        idx = perm[i:i + 256]
        x = augment(to_tensor(xtr[idx.numpy()]).to(a.device))
        loss = loss_fn(net(x), ytr[idx].to(a.device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(xva_t[i:i + 1024].to(a.device)).argmax(1).cpu() for i in range(0, len(yva), 1024)])
    acc = float((pred == yva).float().mean())
    per_set = [f"{float(c.float().mean()):.4f}" for c in torch.split(pred == yva, val_sizes)]
    print(f"epoch {ep + 1}/{a.epochs} loss {loss.item():.3f} val acc {acc:.4f} per set {per_set} ({time.time() - t:.0f}s)", flush=True)
    if acc >= best:
        best = acc
        torch.save(net.state_dict(), a.out)
print("best val acc", best)
