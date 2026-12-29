"""Apply the calibration fold matched to each time block, at every candidate lag."""

import sys, time, json, os
from pathlib import Path
import numpy as np
import torch


from credo.timing.clock_vae import Clock, build
from credo.timing import timeline


def model(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    cfg = data["config"]
    net = Clock(data["dim"], cfg["width"])
    net.load_state_dict(data["model"])
    return net.cuda().eval()


@torch.no_grad()
def estimate(x, paths, dst, kmax=16, block=512, halo=128, batch=160):
    arr, features = timeline.encode(x)
    c, n = x.shape[1], x.shape[0]
    labels = np.r_[np.arange(-kmax, 0), np.arange(1, kmax + 1)]
    view = torch.as_tensor(arr, device="cuda")
    meta = torch.as_tensor(features, device="cuda")
    length = block + 2 * halo
    offsets = torch.arange(-halo, block + halo, device="cuda")
    num = (n + block - 1) // block
    for fold in (0, 1):
        net = model(paths[fold])
        stops = np.arange(num)
        valid = stops[(stops * block // 4096 % 2) == fold]
        for start in range(0, c, 3):
            target = dst / f"fold{fold}_channels{start}.npy"
            if target.is_file():
                continue
            indices = np.arange(start, min(c, start + 3))
            cand = np.column_stack(
                [v.ravel() for v in np.meshgrid(indices, valid, labels, indexing="ij")]
            )
            table = torch.as_tensor(cand, device="cuda")
            values = torch.empty((len(table), block), device="cuda", dtype=torch.uint8)
            for j in range(0, len(table), batch):
                ch, a, k = table[j : j + batch].T
                idx = (a[:, None] * block + offsets[None, :]).clip(0, n - 1)
                data = view[ch[:, None], idx]
                inputs = build(data, meta[ch], k)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = net(inputs)[0]
                # Uniform probability bins keep storage proportional to the number of hypotheses.
                values[j : j + batch] = (
                    (torch.sigmoid(logits[:, halo : halo + block]) * 255.0).round().byte()
                )
            pending = dst / "saving.npy"
            np.save(
                pending,
                values.cpu().numpy().reshape(len(indices), len(valid), len(labels), block),
            )
            pending.replace(target)
            print(
                time.strftime("%F %T"),
                "fold",
                fold,
                "channel",
                start,
                "of",
                c,
                flush=True,
            )
    (dst / "done.json").write_text(
        json.dumps(dict(shape=list(x.shape), block=block, offsets=labels.tolist()))
    )


if __name__ == "__main__":
    wd = Path(sys.argv[1])
    cfg = json.loads((wd / "config.json").read_text())
    estimate(np.load(wd / "dirty.npy"), cfg["models"], Path(cfg["folder"]), kmax=cfg["kmax"])
