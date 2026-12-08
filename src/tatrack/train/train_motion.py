"""Train one LSTM / T-LSTM motion model (Tabel 3.8).

Run: python -m tatrack.train.train_motion --config configs/motion/lstm_h75.yaml [--resume] [--debug]
     [--run-id NAME]

- Loss: MSE over the 75 output steps in normalized space (positions / sigma_n of this H).
- Adam, lr / batch / epochs / patience from the config.
- Training histories get fresh augmentation masks per sample per epoch (on the device).
- Early stopping metric: ADE_px over the 75 steps on the validation windows with their fixed
  masks (aug_mask in the npz), denormalized to px.
- Every epoch writes last.pt (model, optimizer, epoch, best, patience counter, RNG states) and,
  when improved, best.pt into ${DATA_ROOT}/<runs_subdir>/<run_id>/; log.csv gets one row.
- The run folder also holds config.yaml, runinfo.json (versions, commit, device, GPU) and pip_freeze.txt.
"""

from __future__ import annotations

import argparse
import csv
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from tatrack.augment.loss_masks import lstm_inputs, sample_aug_masks, tlstm_inputs
from tatrack.data.windows import load_windows, read_sigma_n, windows_path
from tatrack.models.motion import DECODER, build_model, maybe_compile
from tatrack.utils.config import Config, data_root, load_config, project_root, resolve_path
from tatrack.utils.device import get_device
from tatrack.utils.runinfo import save_run_info
from tatrack.utils.seed import set_seed


# ---------------------------------------------------------------- config / data

def load_train_config(path: Path) -> Config:
    """Motion config with `data` and `augment` configs attached."""
    cfg = load_config(path)
    cfg["data"] = load_config(resolve_path(cfg, cfg["data_config"]))
    cfg["augment"] = load_config(resolve_path(cfg, cfg["augment_config"]))
    return cfg


@dataclass
class Windows:
    """Normalized windows of one split on the device."""

    hist: Tensor              # [N, H, 2] / sigma_n
    fut: Tensor               # [N, F, 2] / sigma_n
    observed: Tensor | None   # [N, H] fixed masks (validation only)

    def __len__(self) -> int:
        return self.hist.shape[0]


def load_split_windows(cfg: Config, split: str, sigma_n: float, device: torch.device,
                       limit: int | None) -> Windows:
    """Windows npz -> device tensors; `limit` keeps the first rows of a seeded permutation."""
    win = load_windows(windows_path(cfg["data"], split, cfg["history"]))
    idx = np.arange(len(win["hist"]))
    if limit is not None and limit < len(idx):
        idx = np.sort(np.random.default_rng(cfg["seed"]).permutation(idx)[:limit])
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a[idx])).to(device)  # noqa: E731
    obs = to(win["aug_mask"]) if "aug_mask" in win else None
    return Windows(to(win["hist"]) / sigma_n, to(win["fut"]) / sigma_n, obs)


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    """Generator on the training device when supported, else on CPU."""
    try:
        return torch.Generator(device=device).manual_seed(seed)
    except RuntimeError:
        return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------- forward helpers

def forward(model: nn.Module, kind: str, hist: Tensor, observed: Tensor) -> Tensor:
    """Encode the history for the model type and predict [B, F, 2]."""
    if kind == "lstm":
        return model(lstm_inputs(hist, observed))
    t = tlstm_inputs(hist, observed)
    return model(t.pos, t.k, t.valid)


def train_epoch(model: nn.Module, kind: str, data: Windows, opt: torch.optim.Optimizer, cfg: Config,
                shuffle_gen: torch.Generator, aug_gen: torch.Generator) -> float:
    """One epoch; fresh augmentation masks per sample. Returns mean MSE (normalized)."""
    model.train()
    total, count = 0.0, 0
    for idx in torch.randperm(len(data), generator=shuffle_gen).split(cfg["train"]["batch_size"]):
        idx = idx.to(data.hist.device)
        hist, fut = data.hist[idx], data.fut[idx]
        observed = sample_aug_masks(len(idx), hist.shape[1], cfg["augment"], aug_gen, aug_gen.device).mask
        loss = nn.functional.mse_loss(forward(model, kind, hist, observed.to(hist.device)), fut)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip = cfg["train"].get("grad_clip_norm")
        if clip:
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        total += loss.item() * len(idx)
        count += len(idx)
    return total / max(count, 1)


@torch.no_grad()
def val_ade_px(model: nn.Module, kind: str, data: Windows, sigma_n: float, batch_size: int) -> float:
    """ADE_px over all 75 steps with the fixed validation masks (denormalized)."""
    model.eval()
    total, count = 0.0, 0
    for idx in torch.arange(len(data)).split(batch_size):
        idx = idx.to(data.hist.device)
        pred = forward(model, kind, data.hist[idx], data.observed[idx])
        err = torch.linalg.vector_norm(pred - data.fut[idx], dim=-1) * sigma_n
        total += err.mean(dim=1).sum().item()
        count += len(idx)
    return total / max(count, 1)


# ---------------------------------------------------------------- checkpoints

def rng_state(gens: dict[str, torch.Generator]) -> dict[str, Any]:
    """All RNG states needed to resume exactly."""
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            **{f"gen_{k}": g.get_state() for k, g in gens.items()}}


def set_rng_state(state: dict[str, Any], gens: dict[str, torch.Generator]) -> None:
    """Restore the states saved by rng_state.

    torch.load(map_location=cuda) moves the saved ByteTensors to the GPU, but set_state needs CPU tensors.
    """
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    for k, g in gens.items():
        g.set_state(state[f"gen_{k}"].cpu())


def check_decoder(ck: dict[str, Any], path: Path) -> None:
    """Refuse checkpoints written with another decoder (old ones have no 'decoder' key)."""
    found = ck.get("decoder", "absolute (D-67 old)")
    if found != DECODER:
        raise SystemExit(f"{path}: decoder '{found}' != '{DECODER}'. Move the old run folder away and retrain.")


def save_checkpoint(path: Path, model: nn.Module, opt: torch.optim.Optimizer, epoch: int, best: float,
                    counter: int, gens: dict[str, torch.Generator], cfg: Config, sigma_n: float) -> None:
    """Atomic write (tmp + rename) so an interrupted Colab session never leaves a broken file."""
    raw = getattr(model, "_orig_mod", model)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": raw.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "best": best,
                "counter": counter, "rng": rng_state(gens), "model_cfg": cfg["model"], "history": cfg["history"],
                "future": cfg["data"]["windows"]["future"], "sigma_n": sigma_n, "run_name": cfg["run_name"],
                "decoder": DECODER}, tmp)
    tmp.replace(path)


def append_log(path: Path, row: dict[str, Any]) -> None:
    """One CSV row per epoch (header on first write)."""
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def save_environment(run_dir: Path, cfg: Config) -> None:
    """config.yaml, runinfo.json (versions, commit, device, GPU) and pip_freeze.txt."""
    save_run_info(run_dir, cfg, project_root(cfg))
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (run_dir / "pip_freeze.txt").write_text(freeze, encoding="utf-8")


# ---------------------------------------------------------------- main loop

def run_dir_for(cfg: Config, run_id: str) -> Path:
    """${DATA_ROOT}/<runs_subdir>/<run_id>."""
    return data_root(cfg["data"]) / cfg["output"]["runs_subdir"] / run_id


def fit(cfg: Config, run_dir: Path, resume: bool, debug: bool) -> dict[str, Any]:
    """Train with early stopping; resumes from last.pt when asked."""
    set_seed(cfg["seed"], cfg["train"]["deterministic"])
    device = get_device(cfg["device"])
    tr, dbg = cfg["train"], cfg["debug"]
    sigma_n = read_sigma_n(cfg["data"], cfg["history"])
    train = load_split_windows(cfg, "train", sigma_n, device, dbg["n_train"] if debug else None)
    val = load_split_windows(cfg, "val", sigma_n, device, dbg["n_val"] if debug else None)
    epochs = dbg["epochs"] if debug else tr["epochs"]

    model = build_model(cfg["model"], future=train.fut.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"])
    gens = {"shuffle": torch.Generator().manual_seed(cfg["seed"]), "aug": make_generator(device, cfg["seed"] + 1)}
    start, best, counter = 1, float("inf"), 0
    if resume and (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        check_decoder(ck, run_dir / "last.pt")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        set_rng_state(ck["rng"], gens)
        start, best, counter = ck["epoch"] + 1, ck["best"], ck["counter"]
        print(f"resumed at epoch {start} (best {best:.3f} px, patience counter {counter})")
    net = maybe_compile(model, tr["compile"])
    kind = cfg["model"]["type"]
    print(f"device={device} train={len(train)} val={len(val)} H={cfg['history']} sigma_n={sigma_n:.3f}")

    for epoch in range(start, epochs + 1):
        if counter >= tr["patience"]:
            break
        t0 = time.time()
        loss = train_epoch(net, kind, train, opt, cfg, gens["shuffle"], gens["aug"])
        ade = val_ade_px(net, kind, val, sigma_n, tr["batch_size"])
        improved = ade < best
        best, counter = (ade, 0) if improved else (best, counter + 1)
        append_log(run_dir / "log.csv", {"epoch": epoch, "train_loss": loss, "val_ade": ade, "best_val_ade": best,
                                         "time_s": round(time.time() - t0, 2)})
        save_checkpoint(run_dir / "last.pt", model, opt, epoch, best, counter, gens, cfg, sigma_n)
        if improved:
            save_checkpoint(run_dir / "best.pt", model, opt, epoch, best, counter, gens, cfg, sigma_n)
        print(f"epoch {epoch:3d} train_loss {loss:.5f} val_ade {ade:.3f} px{' *' if improved else ''}")
        if counter >= tr["patience"]:
            print(f"early stop: no improvement for {tr['patience']} epochs")
    return {"run_dir": str(run_dir), "best_val_ade": best}


def main() -> None:
    """CLI: train one motion model."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", default=None, help="default: run_name (+ '_debug' with --debug)")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt in the run folder")
    parser.add_argument("--debug", action="store_true", help="small subset and few epochs")
    args = parser.parse_args()
    cfg = load_train_config(args.config)
    run_id = args.run_id or (cfg["run_name"] + ("_debug" if args.debug else ""))
    run_dir = run_dir_for(cfg, run_id)
    if run_dir.exists() and (run_dir / "last.pt").exists() and not args.resume:
        raise SystemExit(f"{run_dir} already has last.pt; use --resume or another --run-id")
    run_dir.mkdir(parents=True, exist_ok=True)
    save_environment(run_dir, cfg)
    print(f"run dir: {run_dir}")
    print(fit(cfg, run_dir, args.resume, args.debug))


if __name__ == "__main__":
    main()
