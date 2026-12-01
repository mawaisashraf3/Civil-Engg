# RMLDNet

RMLDNet is a PyTorch lane perception research platform. It combines atmospheric defogging, Swin-B features, a feature pyramid, lane-instance segmentation, and timestamped Kalman tracking. It provides a CLI and a local Streamlit workbench for training, evaluation, image uploads, video uploads, and live camera input.

## Quick start

Create an environment with 64-bit Python 3.11 or 3.12.

```console
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` on PowerShell or `source .venv/bin/activate` on Linux. Then install the dependencies.

```console
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[camera,dev]"
python -m pytest -q
```

The CPU command installs the verified Torch and torchvision pair. Choose the matched CUDA distribution for your driver and omit the CPU step when configuring a GPU environment. [PyTorch installation selector](https://pytorch.org/get-started/locally/).

Generate a small artificial road corpus and train the compact model to exercise the workflow.

```console
rmldnet fixture runs/demo
rmldnet --device cpu --threads 2 train --config runs/demo/fixture.yaml
rmldnet --device cpu --threads 2 evaluate --config runs/demo/fixture.yaml --checkpoint runs/demo/run/best.pt
rmldnet-app --server.address=127.0.0.1
```

In the app, enter `runs/demo/run/best.pt` under **Checkpoint path**. Try `runs/demo/test/000.png` in the Image workspace. For real lane detection, select weights trained on the road domain of interest. The generated fixture is evidence for installation and software behavior only.

## Research and deployment

| Task | Documentation |
|---|---|
| Set up TuSimple, CULane, BDD100K or FoggyLane | [Datasets](docs/datasets.md) |
| Understand the model, training objectives and Kalman parameters | [Architecture](docs/architecture.md) |
| Train, recover, tune, compare, benchmark and deploy | [Workflows](docs/workflows.md) |
| Inspect study claims, code and evidence | [Scientific verification](docs/scientific-verification.md) |
| Inspect real and synthetic validation artifacts | [Results](docs/results.md) |

The repository contains the new implementation and its test infrastructure. The original study checkpoints, licensed datasets, and original predictions are required to reproduce the manuscript's empirical tables.
