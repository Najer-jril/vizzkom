"""Build fixed frame-loss masks for the val and test splits.

Run: python -m tatrack.sim.build_masks [--config configs/masks.yaml]
Writes ${DATA_ROOT}/<output_subdir>/<split>/<seq>.npz (keys '{pattern}_{level}_s{seed}', bool arrays)
plus metadata.json, config.yaml and runinfo.json per split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from tatrack.data.detrac_xml import max_frame_number, split_sequences, xml_dir_for_split
from tatrack.sim.conditions import list_conditions, sequence_mask, targets
from tatrack.utils.config import Config, data_root, load_config, project_root, resolve_path
from tatrack.utils.runinfo import save_run_info

DEFAULT_CONFIG = Path("configs/masks.yaml")


def load_mask_config(path: Path) -> Config:
    """Mask config with the data config attached under `data`; checks val/test base seeds differ."""
    cfg = load_config(path)
    cfg["data"] = load_config(resolve_path(cfg, cfg["data_config"]))
    seeds = [cfg["base_seed"][s] for s in cfg["splits"]]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"base_seed must differ between splits, got {cfg['base_seed']}")
    return cfg


def masks_dir(cfg: Config, split: str) -> Path:
    """${DATA_ROOT}/<output_subdir>/<split>."""
    return data_root(cfg["data"]) / cfg["output_subdir"] / split


def sequence_lengths(cfg: Config, split: str) -> dict[str, int]:
    """Number of frames per sequence = max frame number in its XML."""
    xml_dir = xml_dir_for_split(cfg["data"], split)
    return {seq: max_frame_number(xml_dir / f"{seq}.xml") for seq in split_sequences(cfg["data"], split)}


def build_split(cfg: Config, split: str) -> dict[str, Any]:
    """Write one npz per sequence and return the split metadata."""
    out = masks_dir(cfg, split)
    out.mkdir(parents=True, exist_ok=True)
    conds = list_conditions(cfg)
    lengths = sequence_lengths(cfg, split)
    for seq, n in lengths.items():
        masks = {c.key: sequence_mask(c, n, cfg["fps"], cfg["base_seed"][split], split, seq) for c in conds}
        np.savez_compressed(out / f"{seq}.npz", **masks)
    meta = {
        "split": split, "fps": cfg["fps"], "base_seed": cfg["base_seed"][split],
        "light_source": cfg["light_source"], "n_conditions": len(conds),
        "conditions": [{"key": c.key, "pattern": c.pattern, "level": c.level, "seed": c.seed,
                        "params": c.params, "targets": targets(c, cfg["fps"])} for c in conds],
        "sequences": lengths,
        "rng": "numpy SeedSequence([base_seed, sha256('split|seq|pattern|level|seed') words])",
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    save_run_info(out, cfg, project_root(cfg))
    return meta


def main() -> None:
    """CLI: build masks for every split in the config."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_mask_config(args.config)
    for split in cfg["splits"]:
        meta = build_split(cfg, split)
        print(f"{split}: {len(meta['sequences'])} sequences x {meta['n_conditions']} conditions -> "
              f"{masks_dir(cfg, split)}")


if __name__ == "__main__":
    main()
