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

Create the synthetic demo and start the workbench with its checkpoint and sample image selected.

```console
rmldnet --device cpu --threads 2 demo --launch
```

Open the workbench at the address shown in the terminal. Omit `--launch` to prepare the files only. Use `--port 8502` if port 8501 is occupied. The demo writes its configuration, checkpoint, and evaluation report under `runs/workbench-demo`. For real lane detection, select weights trained on the road domain of interest. [Local workbench](http://127.0.0.1:8501)

## Research and deployment

| Task | Documentation |
|---|---|
| Set up TuSimple, CULane, BDD100K or FoggyLane | [Datasets](docs/datasets.md) |
| Understand the model, training objectives and Kalman parameters | [Architecture](docs/architecture.md) |
| Train, recover, tune, compare, benchmark and deploy | [Workflows](docs/workflows.md) |
| Inspect study claims, code and evidence | [Scientific verification](docs/scientific-verification.md) |
| Inspect real and synthetic validation artifacts | [Results](docs/results.md) |
| Reproduce the real-image Swin-B pilot | [Swin-B pilot](docs/reproduce-swin-b-pilot.md) |
| Download packages, verify distributions, and publish changes | [GitHub delivery](docs/github-delivery.md) |

The repository contains the new implementation and its test infrastructure. The original study checkpoints, licensed datasets, and original predictions are required to reproduce the manuscript's empirical tables.

## Code and research resources

The [foreground weighting study](docs/foreground-weight-study.md) includes the paired experiment, module interfaces, and device configuration. The [figure inventory](figures/original_14/manifest.json) records the 14 preserved manuscript assets. The [validated experiment figures](figures/experiments/) and [derived outputs](results/) are available beside their generation scripts.

Use [CITATION.cff](CITATION.cff) and record the commit used in your experiments. The software is distributed under the [MIT license](LICENSE). Open a [GitHub issue](https://github.com/mawaisashraf3/Civil-Engg/issues) for a reproducible problem or a proposed change. The [delivery guide](docs/github-delivery.md) describes the contribution workflow.
