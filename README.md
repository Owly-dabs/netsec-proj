# swatad: ML attack detection on the SWaT water-treatment plant

We reproduce two published unsupervised detectors, **USAD** (KDD 2020) and **GDN** (AAAI 2021), and two classical baselines, **PCA** and **Isolation Forest**, on the iTrust SWaT dataset (Dec 2015), with WADI (A2, Nov 2019) as a second dataset. We evaluate them more strictly than the papers do, add alarms that name the attacked plant stage, and show the detector running live in a 3D model of the plant.

Models train on **normal data only**. Attack labels are used only for evaluation.

## Demo video

[![Demo: the trained GDN detecting attacks on the 3D SWaT plant](demo/group16_demo_poster.jpg)](demo/group16_demo.mp4)

[`demo/group16_demo.mp4`](demo/group16_demo.mp4) (73 s, subtitled) shows the trained GDN running live on the SWaT recording:

- A recorded attack on a chemical dosing pump is caught 10 s in, in plant time, then repaired.
- A recorded attack on tank T301 is missed.
- We inject an attack on pump P501 by clicking it, and the model catches it.
- False alarms on healthy stages are checked and dismissed.

Idle stretches are cut. The detector was started at test step 660 (`python -m swatad.serve --start 660`) so that the attacks arrive within the first minute.

## Run it

You need **Python 3.10, 3.11 or 3.12** and **Node.js 20.10 or later**. PyTorch 2.3.1 has no build for Python 3.13 or later. On Windows, run the commands in Git Bash or WSL.

```bash
make install    # Python venv + dependencies, then builds the 3D simulation
make start      # trained GDN + 3D plant at http://localhost:3000. Press r to restart both, q or Ctrl-C to stop.
```

If `python3.11` is not on your PATH, name another version: `make install PYTHON=python3.12`.

You may add the following line to the Makefile if you do not have a GPU on your machine or would rather torch ran on your CPU only.

```
install:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu  # ADD THIS LINE
	.venv/bin/pip install -e ".[dev]"
	cd simulation && npm ci && npm run build
```

`make start` needs the SWaT data, which iTrust (SUTD) distributes on request and which is not in this zip. Place the two files as:

```
data/raw/swat/SWaT_Dataset_Normal_v1.xlsx
data/raw/swat/SWaT_Dataset_Attack_v0.xlsx
```

On the first run, `make start` converts them to `data/processed/*.parquet`, which takes about 3 minutes. The trained model `models/swat_gdn_s0.pkl` is included, so nothing is retrained.

### What the demo shows

The detector replays the SWaT test recording at 20× real time. The trained GDN scores each 10-second step as it arrives. Tank levels and pumps follow the recorded values.

- **Recorded attacks** appear on their equipment when the recording reaches them, the first after about 1.5 minutes. The log shows whether the model caught each one and how long it took, in plant time.
- **Click a component** to inject an attack on its signal: a step change, a frozen value or an oscillation. Click again to stop it. The model scores the tampered signal.
- **Drag** to rotate, **scroll** to zoom, **Shift-drag** to pan. **Auto** starts random attacks.

On this model, 19 of the 46 recorded attack-on-equipment cases are detected, after a median of 50 s. Injected step changes on signals that rarely change, such as standby pumps, UV401 and the PLCs, are usually caught. Frozen readings are never caught, because GDN forecasts from the last 5 steps only.

## Implementation

### Dataset

| | Train (normal) | Test | Signals | Attacks |
|---|---|---|---|---|
| SWaT Dec 2015 | 495,000 s | 449,919 s (12.1% attack) | 51 | 35 events |
| WADI A2 2019 | 784,571 s | 172,801 s (5.8% attack) | 93 after cleaning | 14 events |

Preprocessing follows GDN so our numbers are comparable to the paper (`data.py`):

1. Median-downsample by 10, to one row per 10 s. A block counts as attack if at least half its rows are.
2. Drop the first 6 h of training, while tanks fill and pumps start.
3. Min-max scale with training min/max, without clipping, because out-of-range values are attack signal.
4. Hold out the last 10% of training as validation. All thresholds come from it.

### Models

All four implement one interface (`models/base.py`): `fit(train, val)` and `score(x) -> (T,)`, so comparing detectors means changing one flag.

| Model | Source | Anomaly score | Settings |
|---|---|---|---|
| `pca` | Shyu et al. 2003 | squared reconstruction error | 95% variance kept |
| `iforest` | Liu et al. 2008 | negative isolation score | 200 trees |
| `usad` | Audibert et al., KDD 2020 | two-decoder adversarial autoencoder reconstruction error | window 12, latent 40, 70 epochs |
| `gdn` | Deng & Hooi, AAAI 2021 | max over sensors of normalised forecast error | window 5, embed 64, top-k 15, 50 epochs |

GDN learns a graph of which sensors predict each other and forecasts each sensor from the last 50 s. It is our main model because it gives one score per sensor, which we group by plant stage (the digit in the tag: `LIT301` is stage 3).

### Our additions

1. **Deployable thresholds.** Most papers report F1 at the best threshold chosen with test labels (`best_f1`). We also report `val_q999`, the 99.9th percentile of normal validation scores, with a 3-of-5 persistence rule.
2. **Stage alarms with one false-alarm budget** (`alarms.stage_thresholds_fw`). Six independent 99.9% stage thresholds allow up to six times the false alarms. We pick one quantile level for all stages so that any stage alarms on 0.1% of validation steps.
3. **Rolling normalisation** (`--norm-stats rolling`). The official GDN code normalises errors with statistics from the whole test set, which uses future data. We normalise each sensor by its own previous 24 h, ignoring steps that already look like attacks, so an attack is not learned as normal.
4. **Two-timescale alarm** (`alarms.envelope_*`). A rolling baseline adapts to slow change, so a slow enough ramp can go unnoticed (the "boiling frog"). We add an operating envelope that never adapts: tank levels, flows and pressures must stay within their training range plus a tolerance taken from validation data. The alarm fires when either the GDN channel or the envelope channel fires.
5. **Drift guard** (`--drift-tol`, WADI). WADI sensor `2B_AIT_002_PV` is already 4× outside its training range on normal validation data. The guard drops sensors like this using validation data only.

## Evaluation

### Experiment design

- **Seeds.** Every number is the mean ± std over seeds 0, 1 and 2.
- **Metrics.** Point-wise F1, point-adjusted F1 (counts a whole attack if any point is flagged, which inflates scores), composite F1 (Garg et al. 2021), event recall, time to detect, ROC-AUC and PR-AUC.
- **Stage localisation.** For each detected SWaT attack, we check whether the alarm names the truly attacked stage. The ground truth is the root-cause list published by Garg et al. (IEEE TNNLS 2021). 33 of the 35 attacks have one. *Onset* takes the first stage whose alarm starts during the attack; *peak* takes the stage furthest above its threshold. Chance is 0.20.
- **Boiling-frog test** (`scripts/boiling_frog.py`). We ramp a tank level (LIT101, LIT301 or LIT401) to 25% beyond its training range over 10 minutes to 12 hours, inside attack-free stretches of the real test set. A ramp counts as detected when a new alarm starts during it. The same windows without a ramp give the chance rate.

### Results on SWaT

Deployable threshold (`val_q999`):

| GDN normalisation | point-wise F1 | composite F1 | ROC-AUC | deployable |
|---|---|---|---|---|
| fixed validation statistics | 0.28 ± 0.04 | 0.27 ± 0.04 | 0.82 | yes |
| **rolling (ours)** | **0.60 ± 0.15** | **0.51 ± 0.11** | **0.88** | yes |
| test-set statistics (official code) | 0.71 ± 0.13 | 0.57 ± 0.07 | 0.89 | no |

Two-timescale alarm, with 3-of-5 persistence:

| Alarm | precision | point-wise F1 | composite F1 | event recall | alarm segments |
|---|---|---|---|---|---|
| rolling GDN | 0.57 ± 0.28 | **0.60 ± 0.15** | 0.46 ± 0.08 | 0.45 ± 0.04 | 36 |
| **two-timescale** | 0.40 ± 0.10 | 0.53 ± 0.09 | **0.49 ± 0.08** | **0.67 ± 0.01** | 92 |
| envelope alone | 0.53 | 0.65 | 0.55 | 0.57 | 101 |

Stage localisation (family-wise thresholds, persistence):

| Alarm | attacks detected / 33 | right stage, onset | right stage, peak | right stage, misses counted wrong |
|---|---|---|---|---|
| fixed GDN | 26.3 | 0.32 ± 0.04 | 0.39 ± 0.05 | — |
| rolling GDN | 19.3 | 0.52 ± 0.01 | 0.55 ± 0.05 | 0.30 ± 0.03 |
| **two-timescale** | **25.7** | **0.66 ± 0.05** | **0.64 ± 0.04** | **0.52 ± 0.03** |

Boiling-frog ramps detected (chance in brackets):

| Ramp | fixed GDN | rolling GDN | two-timescale | two-timescale median time to detect |
|---|---|---|---|---|
| 10 min | 3/36 (1/12) | 6/36 (2/12) | **20/36** (2/12) | 8 min |
| 1 h | 6/36 (2/12) | 9/36 (3/12) | **27/36** (2/12) | 49 min |
| 3 h | 6/36 (2/12) | 9/36 (3/12) | **27/36** (4/12) | 145 min |
| 6 h | 7/36 (2/12) | 6/36 (2/12) | **33/36** (6/12) | 194 min |
| 12 h | 0/18 (0/6) | 3/18 (1/6) | **18/18** (1/6) | 585 min |

Findings:

- Rolling normalisation lifts deployable F1 from 0.28 to 0.60, close to the official 0.71 that uses future data.
- GDN alone detects smooth ramps only at its chance rate. The two-timescale alarm catches 56–100% of them, once the reading leaves its normal range.
- The two-timescale alarm catches more real attacks (45% → 67%) and names the right stage end-to-end in 52% of attacks, up from 30%. It costs precision: alarm segments rise from 36 to 92.
- A plain range check scores F1 0.65 on SWaT, a strong baseline that published deep models are rarely compared against.
- Choosing the most upstream alarmed stage did not help (0.34 ± 0.03). We report it as a negative result.

Full tables and figures: `results/summary.md` and `results/stage_improvements/`.

## Novelty

- **GDN** (Deng & Hooi 2021) ranks sensors to explain alarms but never checks the ranking against ground truth, and its official code normalises with test-set statistics.
- **Garg et al. 2021** score sensor-level root causes with a threshold chosen using test labels.
- **This project** evaluates stage localisation of deployable alarms against ground truth, calibrates stage alarms to one plant-wide false-alarm budget, replaces test-set normalisation with a causal rolling one, and shows that GDN cannot see smooth ramps. It closes that gap with a non-adaptive operating envelope and tests it against a slow-ramp attacker.

## Reproduce the experiments

Activate the environment with `source .venv/bin/activate`. One run is one dataset, model and seed:

```bash
python -m swatad.run --dataset swat --model gdn --seed 0
```

| Flag | Meaning |
|---|---|
| `--dataset {swat,wadi}` | dataset |
| `--model {pca,iforest,usad,gdn}` | detector |
| `--seed N` | random seed, default 0 |
| `--norm-stats {val,test,rolling}` | GDN error normalisation, default `val` |
| `--reuse` | load the saved model from `models/` instead of training |
| `--reuse-tag T` | with `--reuse`, load the model saved under tag `T` |
| `--tag _x` | suffix for output file names |
| `--drift-tol 1.5` | drop sensors that drift out of range on validation data |
| `--config-from {swat,wadi}` | use the other dataset's hyperparameters |
| `--quick` | 5% of training data, 2 epochs; a smoke test that saves nothing |

| Command | What it does | Time on CPU |
|---|---|---|
| `bash scripts/run_all.sh` | all models × 3 seeds, both datasets | an hour or more |
| `bash scripts/run_improvements.sh` | GDN with fixed, test-set and rolling normalisation, then the boiling-frog test | 7–10 min |
| `python scripts/report.py` | `results/*.json` → `results/summary.md` | seconds |
| `python scripts/figures.py` | score traces, stage heatmaps and protocol bars → `results/fig_*.png` | seconds |
| `python scripts/compare.py` | side-by-side table of the GDN runs | seconds |
| `python -m pytest -q` | Python tests; no dataset needed | under a minute |
| `cd simulation && npm test` | simulation tests | seconds |

Both scripts skip runs that already have results. Each run writes `results/<name>.json` (metrics) and `results/<name>_scores.npz` (raw scores).

## Code layout

```
src/swatad/
  convert.py     raw xlsx/csv → Parquet
  data.py        load, downsample, scale, split, windows, drift guard
  models/        PCA, Isolation Forest, USAD, GDN
  metrics.py     thresholds and metrics
  alarms.py      stage alarms, family-wise thresholds, operating envelope, persistence
  localise.py    SWaT root causes → attacked stage; localisation scoring
  run.py         one experiment run
  serve.py       live detector for the demo
scripts/         experiment grids, report, figures, boiling-frog test
simulation/      3D plant (Three.js) and its Node server
tests/           unit tests
results/         figures and summary tables
presentation/    final presentation slides
demo/            demo video
```
