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

## Colab

`notebooks/02_train_motion.ipynb` mounts Drive, clones or pulls the repo, runs `pip install -e .`,
and calls the CLI commands. Set `REPO_URL` and `DRIVE_DIR` in the notebook first.

## Layout

```
configs/            data.yaml, motion/{lstm,tlstm_inv,tlstm_log}.yaml
src/tatrack/utils   config, seed, device, runinfo
src/tatrack/data    detrac_xml, split, windows, stats
src/tatrack/{models,train,eval,augment}   next stage (empty)
tests/
notebooks/
```

See `DECISIONS.md` for assumptions and open decisions.
