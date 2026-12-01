# GitHub publishing and installation

RMLDNet is maintained on the `main` branch of Civil-Engg. Choose the tracked source to reproduce or modify the implementation. Choose the wheel to install the CLI and workbench from a specific tested commit. [Civil-Engg on GitHub](https://github.com/mawaisashraf3/Civil-Engg)

## Published files

| Location or format | Contents |
| --- | --- |
| `rmldnet/` | Model, datasets, training, evaluation, inference, CLI, and Streamlit app |
| `configs/` and `tests/` | Example dataset configurations and automated checks |
| `docs/` | Architecture, experimental protocols, and validation evidence |
| `Dockerfile` and `.streamlit/` | CPU container definition and Streamlit configuration |
| Wheel | Installable Python package with the `rmldnet` and `rmldnet-app` commands |
| Source distribution | Buildable Python source package with documentation and example configurations |
| Source ZIP | Tracked repository tree from the workflow commit |

## Get the distribution

Open **Actions**, select **Test RMLDNet**, and choose a successful run for the intended commit on `main`. After the Linux and Windows checks pass on Python 3.11 and 3.12, the `distribution` job builds the wheel, source distribution, and source ZIP with a SHA-256 manifest. Sign in to GitHub, download **rmldnet-dist** from the run's **Artifacts** section, and extract it. Use the included `SHA256SUMS` to verify the extracted files. Keep the workflow commit SHA with the files and rebuild from that commit after an artifact expires. [RMLDNet workflow](https://github.com/mawaisashraf3/Civil-Engg/actions/workflows/ci.yml) · [GitHub artifact download guide](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts)

On Linux, verify the files with `sha256sum -c SHA256SUMS` from the extracted directory. In PowerShell, use `Get-FileHash -Algorithm SHA256 -LiteralPath <artifact>` and compare it with that file's entry.

## Install the application

Use 64-bit Python 3.11 or 3.12. Create a virtual environment before installing. Activate it with `.venv/Scripts/Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux.

```console
python -m venv .venv
```

For CPU execution, install the PyTorch pair used in CI. For CUDA execution, select compatible Torch and torchvision builds for the installed driver before installing RMLDNet. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```console
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

For a wheel install, run the following from the directory containing the extracted 0.2.0 wheel. The `app` extra installs Streamlit and video support. Use `camera` in place of `app` to include WebRTC support.

```console
python -m pip install "./rmldnet-0.2.0-py3-none-any.whl[app]"
python -m pip check
rmldnet --help
```

For development, clone the repository. From the checkout, prepare the virtual environment and PyTorch dependencies as described above. Then install the checkout in editable mode.

```console
git clone https://github.com/mawaisashraf3/Civil-Engg.git
cd Civil-Engg
python -m pip install -e ".[app,dev]"
python -m ruff check rmldnet tests
python -m pytest -q
```

## Launch the workbench

```console
rmldnet --device cpu --threads 2 demo --launch
```

The demo prepares a synthetic dataset, a compact-model checkpoint, and an evaluation report under `runs/workbench-demo`. The launch opens the workbench server on port 8501 with that checkpoint selected and the first synthetic test image displayed. Upload another PNG to inspect the image workflow and download the result. Use `--port 8502` when port 8501 is in use. Run `demo` without `--launch` to prepare the files only. Pass a directory after `demo` to place the run elsewhere. [Local workbench](http://127.0.0.1:8501)

For a project checkpoint, start `rmldnet-app --server.address=127.0.0.1` and enter the `best.pt` path in **Checkpoint path**. The workbench supports image and video uploads, evaluation, and training from a prepared configuration. The demo's synthetic images and weights exercise those workflows. Use a checkpoint trained for the road domain of interest for research evaluation. [Research workflows](workflows.md)

## Publish changes to GitHub

From an up-to-date local checkout, create a branch for the proposed changes. Push requires write access to the destination branch. Contributors with read-only access can use their fork as the push remote and open a pull request against Civil-Engg `main`. [GitHub pull request guide](https://docs.github.com/en/pull-requests/how-tos/create-pull-requests/creating-a-pull-request)

```console
git switch main
git pull --ff-only origin main
git switch -c docs/update-publishing-guide
```

After editing, run the same lint and test commands as the CPU workflow. Build the distribution from the repository root.

```console
python -m ruff check rmldnet tests
python -m pytest -q
python -m build --outdir dist
git diff --check
git status --short
```

Stage the reviewed paths. The following example publishes an edit to this guide.

```console
git add docs/github-delivery.md
git diff --cached --stat
git diff --cached
git commit -m "Update GitHub publishing guide"
git push -u origin docs/update-publishing-guide
```

Open a pull request targeting `main`. Review the successful CI jobs. After merging, check the distribution artifact from the `main` run and record its commit SHA and workflow URL for anyone who needs the same distribution.

## Preserve research provenance

Keep licensed images, annotation copies, manuscript files, model checkpoints, private credentials, and unreviewed run outputs in local or approved research storage. Git ignores `data/`, `runs/`, local environments, and checkpoint extensions. Review the staged contents before publishing derived validation summaries. [Dataset preparation](datasets.md) · [Scientific verification](scientific-verification.md)

For each published result, record the Git commit, software and hardware, configuration, random seeds, data manifest and image fingerprints, checkpoint, prediction export, and metric protocol. State the number of clips and images scored. The dataset audit and manuscript audit produce local JSON outputs.

```console
rmldnet audit-data --config path/to/prepared.yaml --hash-images --report runs/split-audit.json
rmldnet audit-manuscript path/to/Manuscript.docx --report runs/manuscript-audit.json
```

Report the scope of each demo and subset run. Reproducing the manuscript's tables requires the study checkpoints, original split manifests, predictions, and timing logs. [Validation results](results.md)
