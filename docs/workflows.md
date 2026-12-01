# Research workflows and operation

Run commands from the repository root. Use `rmldnet --help` and `rmldnet <command> --help` for arguments. Global `--device` and `--threads` flags precede the subcommand.

## Training

```console
rmldnet audit-data --config configs/culane.yaml --hash-images
rmldnet --device cuda train --config configs/culane.yaml
rmldnet --device cuda train --config configs/culane.yaml --resume runs/culane/latest.pt
rmldnet --device cuda evaluate --config configs/culane.yaml --checkpoint runs/culane/best.pt --examples runs/culane/failures --report runs/culane/test.json
```

The four dataset configs use a batch size of eight per step on one device. TuSimple and FoggyLane use 100 epochs. CULane and BDD100K use 50. These batch sizes are new reference settings. Change them before starting a new run based on the device's memory budget. The initial AdamW settings are learning rate 0.0001 and weight decay 0.01 with cosine decay, warmup and gradient clipping. AMP enables CUDA autocasting and GradScaler. Tests cover CPU and have a separately gated CUDA case. Distributed training and the manuscript's four-GPU run are outside this release.

`latest.pt` holds optimizer, scaler, history and split fingerprints at the last complete epoch. `best.pt` is selected by validation loss. Change the output path for independent runs. Resuming an extended schedule recomputes the learning rate for future epochs against the new total. Preserve the original total epochs for exact interruption recovery. Pass the same original configuration. `--initialize` imports model weights into a fresh experiment with a compatible architecture and a new optimizer.

To pretrain the defog estimator, copy a clear dataset config and set `training.phase: defog`, choose a new run directory, and keep the desired research model architecture. Then perform joint FoggyLane adaptation.

```console
rmldnet --device cuda train --config configs/clear-defog-pretrain.yaml
rmldnet --device cuda train --config configs/foggylane.yaml --initialize runs/clear-defog/best.pt
```

The pretraining command expects a user-created configuration based on the instructions above. The FoggyLane trainer checks source disjointness and image hashes across train, validation, and test. Adaptation and model selection read labeled train/validation examples only.

## Comparisons and tuning

```console
rmldnet --device cuda experiment --config configs/culane.yaml --models rmldnet scnn laneatt condlanenet clrnet ufld scl unet --seeds 42 43 44 --report runs/comparison.json
rmldnet --device cuda experiment --config configs/culane.yaml --rates 0.00005 0.0001 0.0002 --report runs/tuning.json
rmldnet ablation-plan --report runs/ablation-plan.json
rmldnet --device cuda experiment --config configs/foggylane.yaml --ablation --seeds 42 43 44 --report runs/ablation.json
rmldnet --device cuda compare-tracking --config path/to/labeled-sequences.yaml --checkpoint runs/foggylane/best.pt --report runs/tracking.json
rmldnet --device cuda domain-test --config configs/culane.yaml --target-config configs/foggylane.yaml --checkpoint runs/culane/best.pt --report runs/cross-domain.json
```

The tuning and comparison commands use validation by default. Freeze the selected hyperparameters and thresholds before using `--split test`. Every run records seed, parameters, manifest fingerprints and weights. The experiment report includes sample standard deviation and t-based 95% confidence intervals across independent seeds. Use `paired_summary` for comparisons with paired seeds. The factorial design has four trainable FPN/defog combinations. `--sequence` tests the two tracker modes on the corresponding frozen checkpoints when labels meet the contiguous sequence contract. Evaluate `visibility_fusion: false` in its own frozen-config experiment. The domain test validates source checkpoint fingerprints and checks source versus target using exact image hashes and available acquisition IDs.

The in-package baselines are trainable research adaptations of key design ideas using a common dense output head and objectives. They use shared resolution, sampler, target rasterization, and metric implementations. The `scl` selection is a locally defined structural comparator because the manuscript's SCL identity is unspecified. For exact named models, preserve the upstream code revision, environment, weights, and invocation. Use [SCNN](https://github.com/XingangPan/SCNN), [LaneATT](https://github.com/lucastabelini/LaneATT), [CondLaneNet](https://github.com/aliyun/conditional-lane-detection), [CLRNet](https://github.com/Turoad/CLRNet), [UFLD](https://github.com/cfzd/Ultra-Fast-Lane-Detection), and [U-Net](https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/).

`score-external` accepts one JSONL record per evaluated frame in the form `{"image":"clip/020.jpg","lanes":[[[0.45,0.4],[0.1,0.9]]]}`. Each coordinate is normalized to the original frame. Include an empty array for a frame without detections. This scorer enforces exact image coverage and reports the same lane-instance metric as the internal evaluator. Source-specific adapters, retraining and controlled upstream timing run in the upstream environment.

## Metrics and timing

Pixel precision, recall, F1, accuracy and mIoU accumulate counts over images. Lane-instance F1 uses one-to-one rasterized overlap matches, normally at IoU ≥ 0.5. Temporal comparisons use the same polyline rasterization for both modes. They report continuity over linked ground truth, ID changes for tracked outputs, and normalized frame-to-frame lateral motion error relative to matched ground truth. Ground truth across frames is linked geometrically, which can be ambiguous at crossings. Record sequence length and coverage alongside the temporal metrics.

```console
rmldnet --device cuda benchmark --checkpoint runs/culane/best.pt --warmup 20 --repetitions 100 --render --profile --report runs/culane/timing.json path/to/road.jpg
```

Use the same machine, input frames, resize, batch, threshold, precision, warmup, host thread count and render settings for comparable throughput. Record model inference and frame decoding policies. Batch timings exclude disk reads and video encoding. For source video throughput with decoding and encoding, use the `video` report. `--profile` counts only operations covered by the PyTorch FLOP profiler. Review checkpoint configuration, parameter memory, latency percentiles and CUDA allocated/reserved peaks. Compare `--bypass-defog` as a frozen-checkpoint sensitivity run. The benchmark repeats the supplied images. Use long videos or authored sequences to measure scene-dependent model and tracking cost.

## Media and deployment

```console
rmldnet image --checkpoint runs/culane/best.pt --output runs/stills input1.jpg input2.jpg
rmldnet video --checkpoint runs/culane/best.pt --side-by-side input.mp4 runs/lanes.mp4
rmldnet-app --server.address=127.0.0.1
docker build -t rmldnet .
docker run --rm -p 127.0.0.1:8501:8501 -v /absolute/weights:/weights:ro rmldnet
```

Use the local workbench in a trusted desktop session. The training and evaluation pages accept local paths on the server and can run long computations. For a hosted deployment, restrict access and configure HTTPS and WebRTC networking. Browser camera access requires the `camera` extra and permission. The optional native CLI camera preview needs an OpenCV GUI build. The default core uses headless OpenCV for video and containers. Video output assumes a constant source frame rate and produces a silent track. Very large uploads and downloads can exhaust app memory. For substantial media use the CLI.

For CUDA troubleshooting, validate the installed GPU driver and run `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`. Match torch and torchvision versions. Reduce batch size, then use a smaller model or image size if needed. State the resulting configuration alongside reported values. For CPU use `--threads` to constrain oversubscription.

## Development

```console
python -m pip install -e ".[app,dev]"
python -m pytest -q
python -m build
```

GitHub Actions repeats CPU tests and wheel builds on Linux and Windows. Add a model through the registry in `models/baselines` and return the shared `logits`, `center_logits`, `embeddings` and `enhanced` fields. Register loaders in `datasets.ADAPTERS` and preserve image, sequence, and source IDs. Each new metric should document unit, matching policy, aggregation and handling of empty targets.

If a Windows profile denies access to pytest's default temporary directory, pass `--basetemp` with a new writable directory under `runs`.
