# tatrack: LSTM–ByteTrack trajectory gap filling

Final-project code for "Penyambungan Trajektori Kendaraan Berbasis LSTM–ByteTrack".
LSTM and T-LSTM encoder-decoder motion models fill frame gaps in ByteTrack tracks.
Dataset: UA-DETRAC (960×540, 25 fps).

Current stage: repository setup and the data pipeline for training the motion models (RM1).
The pipeline reads XML annotations only. It never reads images.

## Setup (local)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Data

Set `data_root` in `configs/data.yaml`, or export `DATA_ROOT`. The folder must contain:

```
DETRAC-Train-Annotations-XML/   60 sequences (official train)
DETRAC-Test-Annotations-XML/    40 sequences (official test)
```

## Pipeline

```bash
python -m tatrack.data.split        # create/verify the 50/10/40 split in configs/data.yaml
python -m tatrack.data.detrac_xml   # XML -> data/processed/tracks_{train,val,test}.parquet
python -m tatrack.data.windows      # -> data/processed/windows_{split}.npz, norm_stats.json (sigma_n)
python -m tatrack.data.stats        # -> runs/stats/{summary,histogram}.csv, stats.json
```

`windows` and `stats` build the parquet files from XML if they are missing.
Each command also writes PNG figures to `runs/figures/<module>/` (`output.figures_dir`).
Pass `--no-plots` to skip them.

| Command | Figures |
|---|---|
| `split` | `split/split_attributes.png`: sequences per split by weather and camera state |
| `detrac_xml` | `tracks/center_density.png`, `tracks/box_height.png`, `tracks/ignored_share_per_sequence.png` |
| `windows` | `windows/window_samples_train.png`, `windows/relative_distribution_train.png` (with ±σn), `windows/window_motion.png`, `windows/windows_per_sequence.png` |
| `stats` | `stats/length_histogram.png`, `stats/length_ecdf.png`, `stats/windows_by_length.png` |

Each command that writes outputs also saves `config.yaml` and `runinfo.json`
(library versions, git commit) next to them.

All paths and parameters are in `configs/`. Relative paths resolve against the project root.
Use `--config` or the `TATRACK_DATA_CONFIG` env var to select another data config.

## Outputs

| File | Content |
|---|---|
| `tracks_<split>.parquet` | `seq, track_id, seg_id, frame, cx, cy, w, h, in_ignored` |
| `ignored_<split>.parquet` | Ignored regions: `seq, left, top, width, height` |
| `windows_<split>.npz` | `hist [N,75,2]`, `fut [N,75,2]` (relative to the first window point), `h [N,150]`, `origin [N,2]`, `seq`, `track_id`, `seg_id`, `start_frame` |
| `norm_stats.json` | `sigma_n` (from train windows only) and window counts |

`tatrack.data.windows.WindowDataset` wraps a windows npz as a PyTorch `Dataset`.

## Frame-loss masks (Fase A)

```bash
python -m tatrack.sim.build_masks     # ${DATA_ROOT}/masks/{val,test}/<seq>.npz + metadata.json (33 conditions per sequence)
python -m tatrack.sim.verify_masks    # runs/masks_verify/summary.csv, per_sequence.csv, mask_raster.png
```

Parameters are in `configs/masks.yaml`. The patterns are uniform, Bernoulli, and Gilbert-Elliott, each at the levels light, medium, and heavy.
Bernoulli and Gilbert-Elliott use seeds 0–4. The uniform pattern is deterministic.

## Windows and augmentation (Fase C)

```bash
python -m tatrack.data.windows   # data/processed/windows_{train,val}_h{25,50,75}.npz, norm_stats_h{H}.json
```

- **Validation windows** carry fixed augmentation masks (`aug_mask`, seed in `configs/augment.yaml`).
- **Training augmentation** is drawn on the fly by `tatrack.augment.loss_masks`.

## Gap evaluator and baselines (Fase B)

```bash
python -m tatrack.eval.gaps --split val                          # CV, KF, linear interpolation on every val gap
python -m tatrack.eval.gaps --split val --set models.cv_gap.w=10 models.kf_gap.q_scale=2
```

- **Configuration:** `configs/gap_eval.yaml` (H_elig, horizon, k bins, baseline parameters).
- **Outputs:** `runs/gap_eval/val/<stamp>/`, containing:
  - `gaps.parquet`: one row per gap per model;
  - `gap_status.csv`: number of eligible and ineligible gaps per reason;
  - `per_sequence.csv`, `per_sequence_seedavg.csv`, `summary.csv`.
- **Test split:** this CLI does not accept it.

## Training motion models (Fase E)

```bash
python -m tatrack.train.train_motion --config configs/motion/lstm_h75.yaml --debug    # local smoke: 512/256 windows, 2 epochs
python -m tatrack.train.train_motion --config configs/motion/lstm_h75.yaml --resume   # full run, or continue it
python -m tatrack.viz.show --config configs/motion/lstm_h75.yaml                      # learning curve + log
```

- **Configs** (9): `configs/motion/lstm_h{25,50,75}.yaml` and `tlstm_{inv,log}_h{25,50,75}.yaml`.
- **Run folder:** `${DATA_ROOT}/runs/<run_id>/`, where run_id defaults to `run_name`, with `_debug` appended in debug mode.
- **Run folder contents:** `last.pt`, `best.pt`, `log.csv`, `config.yaml`, `runinfo.json`, `pip_freeze.txt`, `learning_curve.png`.
- **Overwriting:** if a run already has `last.pt`, the CLI refuses to start unless you pass `--resume`.

## Selection on validation (Fase F)

```bash
python -m tatrack.eval.select --split val                       # needs trained best.pt; writes configs/selected.yaml
python -m tatrack.eval.select --split val --run-suffix _debug   # local check with debug checkpoints (no selected.yaml)
```

- **Grid:** defined in `configs/select.yaml`.
- **Outputs:** `runs/select/<stamp>/`, containing `candidates.csv` (selection ADE_n, FDE_n, coverage per H) and `per_condition.csv`.

## Final test evaluation (Fase G, locked)

```bash
python -m tatrack.eval.eval_final --i-confirm-final-test   # only after configs/selected.yaml is approved
```

Without the flag, or without a real `configs/selected.yaml`, the command refuses to run.

## RM2 detection cache (R1)

```bash
pip install -r requirements.txt   # includes ultralytics==8.4.194 and lap
python -m tatrack.det.cache --split val --seqs MVI_63554 MVI_39781
python -m tatrack.det.cache --split val          # remaining val sequences (cached ones are skipped)
python -m tatrack.det.cache --split test         # allowed to build; only eval_final may read it
```

- **Configuration:** `configs/detector.yaml` (imgsz 640, `det_min_conf` 0.01, NMS IoU 0.7).
- **Weights:** `weights` relative to DATA_ROOT (default `../detector/yolo26n_best.pt`), or `TATRACK_DETECTOR_WEIGHTS`.
- **Images:** `${DATA_ROOT}/DETRAC-Images/<seq>/img*.jpg`, or `TATRACK_IMAGES_ROOT`. On Colab, unzip the images to `/content/images` and set `TATRACK_IMAGES_ROOT=/content/images`.
- **Outputs:** `${DATA_ROOT}/detections/<split>/<seq>.parquet` (`frame, x1, y1, x2, y2, conf, cls`, original pixels) and `metadata.json` (Ultralytics version, weights sha256, per-frame time).

## RM2 tracker (R2)

```bash
python -m tatrack.track.run --split val --seqs MVI_39781 --mask ge_heavy_s0 --motion default
python -m tatrack.track.run --split val --seqs MVI_39781 --mask ge_heavy_s0 --motion kf   # needs configs/selected.yaml
```

- **Configuration:** `configs/track.yaml` (ByteTrack thresholds, `max_lost_frames: 75`, `motion`).
- **Motions:** `default` (ByteTrack, one KF step per update), `kf` (gap-aware, k + 1 steps), `kf_q1` (gap-aware, q = 1; sensitivity run, D-100), `cv` (LS velocity), `lstm`/`tlstm` (interface only until R5). Every motion except `default` needs `configs/selected.yaml`.
- **Frame counter:** `update(dets, frame_idx)` takes the original frame index; frames with mask 0 are never passed in.
- **Outputs:** `runs/track/<stamp>_<motion>_<mask>/`: `<seq>.txt` (MOTChallenge, received frames only), `<seq>_fills.parquet` (filled positions on lost frames), `summary.json`.

## RM2 counting and metrics (R3)

```bash
python -m tatrack.count.lines --split val                              # configs/count_lines.yaml (GT only)
python -m tatrack.eval.rm2 --run runs/track/<stamp>_<motion>_<mask>    # <run>/rm2_eval/
```

- **Configuration:** `configs/rm2_eval.yaml` (row range 30–70%, IoU 0.5, ignored-region filter).
- **Counting:** Ĉ, C, E (%), ΔC, plus `n_by_filled` and `n_by_filled_not_reconnected` (TD-005 audit).
- **Tracking:** IDF1, IDSW, Frag (TrackEval) on received frames only.
- **Report groups:** `groups.csv` has one row per detector group, `unseen` and `seen` (D-91).

## Demo and slide assets (R4)

```bash
python -m tatrack.viz.demo --seq MVI_39781 --mask ge_heavy_s0 --left default --right kf   # runs/demo/<stamp>_.../
python -m tatrack.viz.rm1_assets                                                         # runs/assets/rm1/<select stamp>/
```

- **Demo:** `demo.mp4` (H.264, 25 fps, 1920×596) and `summary.csv` per panel. `--limit N` renders a short preview. Config: `configs/demo.yaml`.
- **RM1 assets:** condition table, ADE_n per k bin, error per step (needs `${DATA_ROOT}/runs/<run>/diagnose/step_error.csv` from Colab), gap coverage per H. Config: `configs/rm1_assets.yaml`.
- **Sensitivity runs:** `--motion kf_q1|cv_w10|cv_w25` (D-100, D-111), reported separately.

## GT check

```bash
python -m tatrack.data.gt_check --split val   # runs/gt_check/val/<stamp>/: |Δ²| < 0.01 px share, run lengths, examples, slide asset
python -m tatrack.eval.gt_linearity           # runs/gt_check/linearity/<stamp>/: RM1 val gaps, linear GT vs turning point
```

## Order of commands: local, then Colab

Local (MacBook, CPU/MPS):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest
python -m tatrack.data.split            # verify the 50/10/40 split
python -m tatrack.data.detrac_xml       # XML -> parquet
python -m tatrack.data.windows          # windows + sigma_n per H, fixed val masks
python -m tatrack.data.stats
python -m tatrack.sim.build_masks       # Fase A
python -m tatrack.sim.verify_masks
python -m tatrack.eval.gaps --split val # Fase B baselines
for c in configs/motion/*.yaml; do python -m tatrack.train.train_motion --config $c --debug; done   # Fase E smoke
```

Colab (A100): commit and push, then open `notebooks/02_train_motion.ipynb`.

1. Set `REPO_URL`, `REPO_DIR`, and `DATA_ROOT` with `%env`. `DATA_ROOT` is the dataset folder on Drive.
2. Run all cells.

The notebook only calls the CLI. Figures are shown with `%run src/tatrack/viz/show.py ...`, which runs inside the kernel so that the images render in the cell output.

## Layout

```
configs/            data.yaml, eval.yaml, motion/{lstm,tlstm_inv,tlstm_log}.yaml, baselines/{cv_gap,kf_gap}.yaml
src/tatrack/utils   config, seed, device, runinfo
src/tatrack/data    detrac_xml, split, windows, stats
src/tatrack/viz     matplotlib style, data and eval figures, notebook display helpers
src/tatrack/models  cells (LSTM, T-LSTM), seq2seq encoder-decoder
src/tatrack/augment history frame-drop masks
src/tatrack/baselines gap-aware CV and KF
src/tatrack/train   motion training CLI
src/tatrack/eval    metrics, shared protocol, eval CLIs (motion, baselines, compare)
tests/
notebooks/
```

See `DECISIONS.md` for assumptions and open decisions.
