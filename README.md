# RMLDNet — Lane Detection and Tracking in Roadway Images and Sequences

RMLDNet is a PyTorch research platform for estimating lane markings from monocular road images, including scenes with reduced visibility. A learned atmospheric restoration module estimates transmission and airlight and gates the restored image. A hierarchical Swin encoder and a visibility-conditioned feature pyramid combine cues from several resolutions. Dense foreground, centerline, and embedding predictions are decoded into individual polylines. For ordered inputs, an optional timestamp-aware Kalman tracker associates polylines and bridges short gaps in detections. The platform includes dataset adapters, training and checkpoint recovery, shared and native scoring, and a Streamlit workbench.

## Research contributions

- **Visibility-conditioned lane features.** The transmission estimate guides both image restoration and scale fusion.
- **Instance-level geometry and temporal tracking.** A shared decoder separates lane instances before optional sequence association.
- **Reproducible evaluation.** Source-group and image-hash audits, separate pixel and lane metrics, native TuSimple scoring, recorded timing scope, and paired-seed experiments make the results traceable.

## Framework architecture

```mermaid
flowchart LR
    A["RGB frame"] --> B["Resize and scale to 0–1"]
    B --> C["Learned atmospheric restoration and gate"]
    B -. "Optional bypass" .-> D["ImageNet normalization and padding"]
    C -- "Enhanced RGB" --> D
    D --> E["Four-stage Swin-B encoder"]
    E -- "Multiscale features" --> F["Top-down FPN and scale fusion"]
    C -- "Estimated transmission" --> F
    F --> G["Lane head: foreground, centerline, embeddings"]
    G --> H["Instance grouping and polyline decoding"]
    H --> I["Frame lane polylines"]
    H -- "Ordered frames and timestamps" --> J["Association and Kalman tracking"]
    J --> K["Tracked lane polylines"]
```

The full configuration uses Swin-B. The compact variant is used for small CPU studies. Restoration, pyramid fusion, and tracking can be configured independently. [Architecture, objectives, and tracker parameters](docs/architecture.md)

| Module | Responsibility |
| --- | --- |
| [Model](rmldnet/models/rmldnet.py), [Swin encoder](rmldnet/models/swin_encoder.py), [FPN](rmldnet/models/fpn.py) | Frame model, multiscale features, and transmission-conditioned scale fusion |
| [Defogger](rmldnet/models/defog.py), [lane head](rmldnet/models/head.py) | Atmospheric restoration and dense lane predictions |
| [Dataset adapters](rmldnet/datasets/__init__.py), [integrity audit](rmldnet/datasets/integrity.py) | Canonical records, acquisition groups, and duplicate checks |
| [Trainer](rmldnet/training/trainer.py), [losses](rmldnet/training/losses.py) | Optimization, validation, and loss calculation |
| [Evaluator](rmldnet/evaluation/runner.py), [metrics](rmldnet/evaluation/metrics.py) | Split-based scoring, matching, and evaluation reports |
| [Predictor](rmldnet/inference/predictor.py), [tracker](rmldnet/inference/tracking.py), [workbench](rmldnet/app/main.py) | Checkpoint inference, temporal association, and interactive workflows |

## Repository structure

```text
configs/                 Dataset and experiment YAML files
docs/                    Architecture, workflows, validation, and publication guides
figures/original_14/      The 14 images embedded in R1, with SHA-256 hashes
figures/experiments/      Plots generated from experimental records
results/                 Machine-readable research outputs and artifact inventory
rmldnet/                 Models, datasets, training, evaluation, inference, and app
scripts/                 Pilot preparation, paired study, and figure generation
tests/                   Unit and end-to-end tests
.github/workflows/       Linux and Windows CI
```

## Installation

Use 64-bit Python 3.11 or 3.12. Run commands from the repository root.

```console
git clone https://github.com/mawaisashraf3/Civil-Engg.git
cd Civil-Engg
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. The following installs the CPU PyTorch build and the app, camera, and development dependencies.

```console
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[camera,dev]"
python -m pytest -q
rmldnet --device cpu --threads 2 demo --launch
```

The demo generates synthetic data and a checkpoint locally and prints the workbench address. For CUDA, install a matching Torch and torchvision build for the GPU driver before installing the package. [Dependencies](pyproject.toml) · [GPU setup, Docker, and troubleshooting](docs/workflows.md) · [Dockerfile](Dockerfile)

## Dataset preparation

```mermaid
flowchart LR
    A["Obtain dataset release and labels"] --> B["Set the loader, root, and manifests in YAML"]
    B --> C["Parse labels and identify acquisition groups"]
    C --> D["Keep whole groups in one partition"]
    D --> E["Audit missing files and cross-split image hashes"]
    E --> F["Freeze train, validation, and test manifests"]
    F --> G["Resize and rasterize targets"]
    G --> H["Apply configured augmentation during training"]
```

| Dataset | Example configuration | Expected annotations |
| --- | --- | --- |
| TuSimple | [tusimple.yaml](configs/tusimple.yaml) | JSONL with image paths, row samples, and lane coordinates |
| CULane | [culane.yaml](configs/culane.yaml) | Split lists and per-image lane coordinate files |
| BDD100K | [bdd100k.yaml](configs/bdd100k.yaml) | Lane-marking labels in Scalabel format |
| FoggyLane | [foggylane.yaml](configs/foggylane.yaml) | JSONL with image, lane geometry, and acquisition provenance |

For the documented 16-frame real-image pilot, prepare and audit the fixed 8/4/4 split with the following commands. For full datasets, obtain the official releases, set `data.root` and the split paths, and audit the chosen configuration. [Dataset formats and source links](docs/datasets.md) · [Pilot preparation script](scripts/prepare_tusimple_pilot.py)

```console
python scripts/prepare_tusimple_pilot.py --output data/tusimple-pilot
rmldnet audit-data --config configs/tusimple-swin-b-pilot.yaml --hash-images --report runs/tusimple-swin-b-pilot/integrity.json
```

## Training and validation

```mermaid
flowchart LR
    A["Frozen training split and configuration"] --> B["Forward pass and task losses"]
    B --> C["Backpropagation and AdamW update"]
    C --> D["Validate at epoch end"]
    V["Frozen validation split"] --> D
    D --> E["Save latest optimizer and history state"]
    D --> F["Save best checkpoint when validation loss improves"]
    E -- "Next epoch or resume" --> B
    F --> G["Freeze checkpoint and decoding settings"]
```

```console
rmldnet --device cpu --threads 2 train --config configs/tusimple-swin-b-pilot.yaml
rmldnet --device cuda train --config configs/culane.yaml
rmldnet --device cuda train --config configs/culane.yaml --resume runs/culane/latest.pt
```

The CULane examples require a prepared dataset and CUDA. Select a fresh output directory for an independent run and preserve the original configuration for resuming. [Full Swin-B CPU pilot](docs/reproduce-swin-b-pilot.md) · [Training, ablations, and cross-domain evaluation](docs/workflows.md)

## Evaluation

```mermaid
flowchart LR
    A["Frozen best checkpoint and held-out split"] --> B["Predict using fixed thresholds"]
    B --> C["Aggregate pixel metrics"]
    B --> D["Match lane instances by raster IoU"]
    B --> E["Export native benchmark predictions"]
    E --> F["Score using the benchmark protocol"]
    C --> G["Compare reports with configuration and evidence"]
    D --> G
    F --> G
```

```console
rmldnet --device cpu --threads 2 evaluate --config configs/tusimple-swin-b-pilot.yaml --checkpoint runs/tusimple-swin-b-pilot/best.pt --report runs/tusimple-swin-b-pilot/evaluation.json
rmldnet --device cpu --threads 2 export-official --config configs/tusimple-swin-b-pilot.yaml --checkpoint runs/tusimple-swin-b-pilot/best.pt runs/tusimple-swin-b-pilot/native.jsonl
rmldnet score-tusimple --predictions runs/tusimple-swin-b-pilot/native.jsonl --labels data/tusimple-pilot/test.jsonl --report runs/tusimple-swin-b-pilot/tusimple-score.json
rmldnet simulate-tracking --seed 42 --report runs/synthetic-tracking.json
```

Shared lane F1 uses one-to-one matches at raster IoU ≥ 0.5 in the pilot. Native TuSimple separately reports point accuracy, false positives, and false negatives and applies a 200 ms runtime gate. Compare like metrics and state hardware, input size, and timing scope. [Evaluation protocols and benchmark commands](docs/workflows.md)

## Inference

```mermaid
flowchart LR
    A["Image, video, or camera"] --> B["Prepare frame"]
    W["Compatible checkpoint"] --> C["Predict and decode lanes"]
    B --> C
    C --> D{"Ordered stream with tracking enabled?"}
    D -- "Yes" --> E["Associate and update lane tracks"]
    D -- "No" --> F["Use frame detections"]
    E --> G["Overlay and export"]
    F --> G
```

Replace `road.jpg` and `road.mp4` with your media. Use a checkpoint trained on the target road domain for practical evaluation.

```console
rmldnet --device cpu image --checkpoint runs/tusimple-swin-b-pilot/best.pt --output runs/stills road.jpg
rmldnet --device cpu video --checkpoint runs/tusimple-swin-b-pilot/best.pt --side-by-side road.mp4 runs/lanes.mp4
rmldnet-app --server.address=127.0.0.1
```

Select the checkpoint in the workbench for image, video, or browser camera input. Browser camera access requires permission. [Media workflows and deployment](docs/workflows.md)

## Experimental results

| Experiment | Recorded outcome | Scope |
| --- | --- | --- |
| Foreground weight 1 vs 4 | Seed 42 pixel F1 rose from 0.0813 to 0.3384. The other two seeds scored zero for both weights. All six runs matched 0/15 lanes. | Four held-out TuSimple images and three paired seeds. [Run records](results/foreground-weight.json) |
| Local U-Net and SCNN | Both scored zero pixel F1 and matched 0/15 lanes. | One seed and the same sparse split. [Run records](results/dense-baselines.json) |
| Full Swin-B CPU pilot | Matched 0/15 lanes. All four native exports exceeded the 200 ms limit. | Random initialization, one epoch, and four held-out images. [Pilot evaluation](results/verification/swin-b-evaluation.json) · [Native score](results/verification/swin-b-tusimple-score.json) |
| Controlled Kalman tracking | Link continuity increased from 172/238 to 238/238. | Generated lanes with prescribed noise and dropped observations. [Simulation report](results/verification/synthetic-tracking.json) |

These pilots document model behavior under the recorded conditions. Dataset-scale, cross-dataset, and GPU performance still require dedicated validation. The legacy plots below are retained as manuscript assets, with arithmetic discrepancies documented in the [validation notes](docs/results.md).

## Available figures

Every R1 image is linked below in manuscript order. The [SHA-256 manifest](figures/original_14/manifest.json) records the preserved image bytes.

| R1 figures | Topic |
| --- | --- |
| [1](figures/original_14/fig-01.png), [2](figures/original_14/fig-02.png) | Prior approaches and roadway sensing relationships |
| [3](figures/original_14/fig-03.png), [4](figures/original_14/fig-04.png) | RMLDNet frame architecture and temporal tracking |
| [5](figures/original_14/fig-05.png), [6](figures/original_14/fig-06.png) | CULane metric panel and qualitative examples |
| [7](figures/original_14/fig-07.png), [8](figures/original_14/fig-08.png) | BDD100K metric panel and qualitative examples |
| [9](figures/original_14/fig-09.png), [10](figures/original_14/fig-10.png) | TuSimple metric panel and qualitative examples |
| [11](figures/original_14/fig-11.png), [12](figures/original_14/fig-12.png) | FoggyLane metric panel and qualitative examples |
| [13](figures/original_14/fig-13.png), [14](figures/original_14/fig-14.png) | Held-out pilot example and compact training curves |

![Held-out foreground pixel F1 across three paired seeds](figures/experiments/foreground-weight.png)

[Paired foreground-weighting plot](figures/experiments/foreground-weight.png) · [Plot source](scripts/plot_foreground_weight.py)

## Reproducibility and data

After preparing the pilot, run the paired study in a fresh output directory. Record the Git revision, environment, device, split fingerprints, and complete run configuration.

```console
git rev-parse HEAD
python scripts/foreground_weight_study.py --data data/tusimple-pilot --output runs/foreground-weight
python scripts/plot_foreground_weight.py runs/foreground-weight/comparison.json figures/experiments/foreground-weight.png
```

The [results inventory](results/README.md) links the published reports and describes their scope. Obtain raw benchmark data from the dataset sources under their terms. [Paired-study instructions](docs/foreground-weight-study.md) · [Scientific verification](docs/scientific-verification.md)

## Citation, license, and contact

Cite this software using [CITATION.cff](CITATION.cff) and include the exact commit used for an experiment. Source code is provided under the [MIT License](LICENSE). Third-party datasets retain their original terms.

Use this repository’s **Issues** tab to contact the maintainers about reproducibility or defects. Include the commit, device, configuration, command, and a minimal example. For a contribution, open a pull request with the rationale, tests, and any changes to experiment settings or documented interfaces. [Contribution and delivery guide](docs/github-delivery.md)
