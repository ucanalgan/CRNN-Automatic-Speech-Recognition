import torch
from pathlib import Path

ckpts = sorted(Path("checkpoints").glob("epoch_*.pt"),
               key=lambda p: int(p.stem.split("_")[1]))
print(f"checkpoints: {len(ckpts)} (latest: {ckpts[-1].name})")
best = (None, 1.0)
for p in ckpts:
    c = torch.load(p, map_location="cpu", weights_only=True)
    w = c.get("dev_wer")
    if w is not None:
        e = c["epoch"]
        if w < best[1]:
            best = (e, w)
        if e % 5 == 0 or p == ckpts[-1]:
            print(f"epoch {e}: dev WER {w:.2%}")
print(f"BEST: epoch {best[0]} dev WER {best[1]:.2%}")
