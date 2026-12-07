"""Sequence-level split: 50 train / 10 val (from official train) / 40 test (official test)."""

from __future__ import annotations

import argparse
import random
import re
from collections import Counter
from pathlib import Path

from lxml import etree

from tatrack.utils.config import Config, data_root, default_data_config_path, figures_dir, load_config

SPLIT_KEYS = ("train", "val", "test")
BEGIN_MARK = "# BEGIN GENERATED SPLIT"
END_MARK = "# END GENERATED SPLIT"
LOCATION_KEYS = ("location", "loc", "site", "place", "scene_location")


def list_sequences(xml_dir: Path) -> list[str]:
    """Sorted sequence names (XML file stems) in a folder."""
    return sorted(p.stem for p in xml_dir.glob("*.xml"))


def make_split(official_train: list[str], official_test: list[str], n_val: int, seed: int) -> dict[str, list[str]]:
    """Pick `n_val` validation sequences from the official train set with a fixed seed."""
    pool = sorted(official_train)
    if n_val >= len(pool):
        raise ValueError(f"n_val={n_val} must be smaller than {len(pool)} train sequences")
    val = sorted(random.Random(seed).sample(pool, n_val))
    split = {"train": [s for s in pool if s not in set(val)], "val": val, "test": sorted(official_test)}
    assert_disjoint(split)
    return split


def assert_disjoint(split: dict[str, list[str]]) -> None:
    """Raise if any sequence appears twice within or across splits."""
    counts = Counter(s for seqs in split.values() for s in seqs)
    dupes = sorted(s for s, c in counts.items() if c > 1)
    if dupes:
        raise ValueError(f"Sequences in more than one split: {dupes}")


def render_split_block(split: dict[str, list[str]]) -> str:
    """YAML text for the generated split block (indented under `split:`)."""
    lines = [f"{BEGIN_MARK} (python -m tatrack.data.split) - do not edit by hand"]
    for key in SPLIT_KEYS:
        lines.append(f"  {key}_sequences:  # {len(split[key])}")
        lines.extend(f"    - {s}" for s in split[key])
    lines.append(END_MARK)
    return "\n".join(lines)


def write_split_to_config(cfg_path: Path, split: dict[str, list[str]]) -> None:
    """Replace the marked block in data.yaml, keeping the rest of the file and its comments."""
    text = cfg_path.read_text(encoding="utf-8")
    pattern = re.compile(rf"^{re.escape(BEGIN_MARK)}.*?^{re.escape(END_MARK)}$", re.S | re.M)
    if not pattern.search(text):
        raise ValueError(f"Split markers not found in {cfg_path}")
    cfg_path.write_text(pattern.sub(lambda _: render_split_block(split), text), encoding="utf-8")


def read_sequence_attributes(xml_path: Path) -> dict[str, str]:
    """Attributes of <sequence_attribute> (reads only the XML head)."""
    for _, el in etree.iterparse(str(xml_path), events=("end",), tag="sequence_attribute"):
        return dict(el.attrib)
    return {}


def collect_attributes(cfg: Config, split: dict[str, list[str]]) -> dict[str, dict[str, dict[str, str]]]:
    """Sequence attributes per split: split -> seq -> {attribute: value}."""
    root = data_root(cfg)
    dirs = {"test": root / cfg["annotations"]["test_xml_dir"]}
    dirs["train"] = dirs["val"] = root / cfg["annotations"]["train_xml_dir"]
    return {k: {s: read_sequence_attributes(dirs[k] / f"{s}.xml") for s in split[k]} for k in SPLIT_KEYS}


def location_report(attrs: dict[str, dict[str, dict[str, str]]]) -> str:
    """Report location overlap between train/val and test, or state that no location metadata exists."""
    keys = sorted({a for per_split in attrs.values() for d in per_split.values() for a in d})
    loc_keys = [k for k in keys if any(tag in k.lower() for tag in LOCATION_KEYS)]
    lines = [f"Sequence-level attributes found in XML: {keys}"]
    if not loc_keys:
        lines.append("Location metadata: NOT AVAILABLE in the annotations. Location overlap cannot be reported.")
    else:
        key = loc_keys[0]
        locs = {k: {d.get(key) for d in attrs[k].values()} for k in SPLIT_KEYS}
        lines.append(f"Locations in train/val and test ({key}): {sorted((locs['train'] | locs['val']) & locs['test'])}")
    for attr in keys:
        for k in SPLIT_KEYS:
            lines.append(f"  {attr} [{k}]: {dict(sorted(Counter(d.get(attr) for d in attrs[k].values()).items()))}")
    return "\n".join(lines)


def current_split(cfg: Config) -> dict[str, list[str]]:
    """Split lists stored in the config (may be empty)."""
    return {k: list(cfg["split"].get(f"{k}_sequences") or []) for k in SPLIT_KEYS}


def main() -> None:
    """CLI: generate the split (if absent or --force), write it to data.yaml, print a report."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=default_data_config_path())
    parser.add_argument("--force", action="store_true", help="regenerate even if lists exist")
    parser.add_argument("--no-plots", action="store_true", help="skip figures")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = data_root(cfg)
    official_train = list_sequences(root / cfg["annotations"]["train_xml_dir"])
    official_test = list_sequences(root / cfg["annotations"]["test_xml_dir"])
    print(f"Official XML: train={len(official_train)}, test={len(official_test)} (data_root={root})")

    split = current_split(cfg)
    if args.force or not all(split.values()):
        split = make_split(official_train, official_test, cfg["split"]["n_val"], cfg["split"]["seed"])
        write_split_to_config(Path(cfg["_config_path"]), split)
        print(f"Wrote split to {cfg['_config_path']}")
    assert_disjoint(split)
    if set(split["train"]) | set(split["val"]) != set(official_train) or set(split["test"]) != set(official_test):
        raise ValueError("Config split does not match the official train/test sequence sets")
    print(f"Split sizes: train={len(split['train'])}, val={len(split['val'])}, test={len(split['test'])}")
    print(f"Validation sequences: {split['val']}")
    attrs = collect_attributes(cfg, split)
    print(location_report(attrs))
    if not args.no_plots:
        from tatrack.viz.data_plots import plot_split_attributes
        for p in plot_split_attributes(attrs, figures_dir(cfg, "split")):
            print(f"Figure: {p}")


if __name__ == "__main__":
    main()
