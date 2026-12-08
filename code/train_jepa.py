"""Pre-train the small JEPA world model on base-regime (constant-velocity) Moving MNIST.
Usage: python train_jepa.py --seed 0 --steps 6000
"""
import argparse, json, os, time
import numpy as np
import torch
from envsel import TrainClips
from model import JEPA, jepa_loss

class Seeded(torch.utils.data.IterableDataset):
    def __init__(self, seed, batch):
        self.seed, self.batch = seed, batch

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        return iter(TrainClips(seed=10_000 * (self.seed + 1) + wid, batch=self.batch))


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = ROOT + ("/results/models_balls" if os.environ.get("AMII_ENV") == "balls" else "/results/models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    model = JEPA().to(device)
    opt = torch.optim.AdamW(list(model.enc.parameters()) + list(model.pred.parameters()),
                            lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)

    dl = torch.utils.data.DataLoader(Seeded(a.seed, a.batch), batch_size=None, num_workers=a.workers,
                                     persistent_workers=True, prefetch_factor=4)
    log = []
    t0 = time.time()
    it = iter(dl)
    for step in range(1, a.steps + 1):
        clips = next(it).to(device, non_blocking=True)
        loss, info = jepa_loss(model, clips)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        model.ema_update(0.99)
        if step % 200 == 0 or step == 1:
            info.update(step=step, loss=loss.item(), sec=round(time.time() - t0, 1))
            log.append(info)
            print(json.dumps(info), flush=True)
    os.makedirs(MODELS, exist_ok=True)
    torch.save(model.state_dict(), f"{MODELS}/jepa_seed{a.seed}.pt")
    manifest = dict(env=os.environ.get("AMII_ENV", "mnist"), seed=a.seed, steps=a.steps, batch=a.batch, lr=a.lr, device=device,
                    gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
                    torch=torch.__version__, train_sec=round(time.time() - t0, 1),
                    final=log[-1], log=log)
    with open(f"{MODELS}/jepa_seed{a.seed}.json", "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
