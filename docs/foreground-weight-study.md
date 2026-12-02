# Foreground weighting study

The dense lane target occupies a small fraction of the image. The experiment changes the positive term in foreground binary cross-entropy while keeping the centerline, Dice, overlap, instance, and restoration losses fixed. The new `training.foreground_positive_weight` setting requires a finite positive scalar. Its default of 1 preserves existing configurations and checkpoint recovery. A value of 4 multiplies the positive log-likelihood contribution by four. The loss still averages over all spatial samples, so comparisons of training objective magnitude across weights require care.

The study pairs weights 1 and 4 at seeds 42, 43, and 44. Each compact model uses the same eight training, four validation, and four held-out TuSimple frames, 24 epochs, batch size four, resolution 160 × 96, probability threshold 0.45, polyline width 5 pixels, and matching IoU 0.5. The minimum validation objective selects a checkpoint separately within each condition. These comparisons test a fixed intervention on one small sample. Validation checkpoints use a weight-dependent objective and therefore may occur at different epochs.

```console
python scripts/prepare_tusimple_pilot.py --output data/tusimple-pilot
python -m pip install -e ".[app,dev]"
python scripts/foreground_weight_study.py --data data/tusimple-pilot --output runs/foreground-weight
python scripts/plot_foreground_weight.py runs/foreground-weight/comparison.json figures/experiments/foreground-weight.png
```

Run in a fresh output directory for each repeat. The complete report contains per-run configuration, optimizer history, validation and test results, and the image-hash audit. Checkpoints and images stay in the local run directory. The published summary contains derived measures and public protocol identifiers.

# Developer reference

| Interface | Contract |
| --- | --- |
| `rmldnet.config.load_config` | YAML to typed model, data, training, and inference configuration |
| `rmldnet.datasets.read_splits` | Configuration to canonical records grouped by partition |
| `rmldnet.datasets.preprocessing.LaneDataset` | Records to image tensors and rasterized targets |
| `rmldnet.models.build_model` | Model settings to a PyTorch module |
| `rmldnet.training.trainer.train` | Run configuration to per-epoch history and recoverable checkpoints |
| `rmldnet.inference.predictor.Predictor.from_checkpoint` | Weights and stored configuration to a frame predictor |
| `rmldnet.evaluation.runner.evaluate` | Fixed checkpoint and split to pixel, instance, timing and scenario reports |
| `rmldnet.evaluation.tusimple_score.score_tusimple` | Native prediction and label JSONL to TuSimple scores |

```python
from rmldnet.config import load_config
from rmldnet.evaluation.runner import evaluate

config = load_config("configs/tusimple-swin-b-pilot.yaml")
report = evaluate(
    "runs/tusimple-swin-b-pilot/best.pt", config.data, split="test", device="cpu"
)
print(report["instances"]["f1"])
```

A dataset adapter must preserve source and clip identity before rasterization. A new detector registered through the model factory must emit the documented segmentation, centerline, and embedding fields. Audit splits after conversion and keep fixed test records across runs. Run Ruff and pytest before publishing changes. The experimental PNG generator uses Pillow. Install it with the application dependencies or `python -m pip install Pillow`.

The application supports CPU and a single selected CUDA device. Choose a PyTorch and torchvision pair for the installed driver, verify `torch.cuda.is_available()`, then select `--device cuda`. Use a smaller batch or the Swin gradient-checkpointing option if GPU memory is exhausted. Mixed precision is enabled through the training configuration on CUDA. Multi-GPU training requires a separate distributed training implementation.

See [architecture](architecture.md), [datasets](datasets.md), [training and inference workflows](workflows.md), and [installation and delivery](github-delivery.md).
