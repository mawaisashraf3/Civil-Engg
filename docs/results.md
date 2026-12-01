# Validation results

## Manuscript table arithmetic

The audit read all 32 method rows across Tables 1–4. Thirty-one fail the stated harmonic-mean relation after accounting for rounding to one decimal place. The compatible row is U-Net on FoggyLane. The calculation below uses the printed precision and recall and does not recover values from raw predictions.

| Dataset | Printed RMLDNet F1 | Harmonic F1 from printed P and R | Printed minus calculated |
|---|---:|---:|---:|
| CULane | 89.6% | 91.9207% | −2.3207 percentage points |
| BDD100K | 92.7% | 92.4000% | +0.3000 percentage points |
| TuSimple | 92.5% | 95.9996% | −3.4996 percentage points |
| FoggyLane | 93.4% | 92.8467% | +0.5533 percentage points |

- **CULane accuracy.** SCNN is listed at 93.5%. RMLDNet and SCL are each listed at 93.1%.
- **BDD100K accuracy.** CLRNet is listed at 94.8%, above RMLDNet's 93.5%.
- **Ablation settings.** Configurations A and B list the same FPN, Kalman, and defogging flags. No distinguishing setting is given. The full configuration gives 92.9% TuSimple F1 in Table 5 and 92.5% in Table 3.
- **IoU and accuracy.** The audit derives foreground IoU and mean binary IoU conditional on precision, recall and accuracy sharing one confusion matrix. Metric definitions and raw counts are needed to determine the origin of the listed values.
- **FPS.** Hardware and timing scope for the original inference values are undocumented. A new run should record frame or batch size, warmup, CUDA synchronization, defogging, lane decoding, tracking, overlay and codec scope.

Re-run the source audit against a local copy of the manuscript.

```console
rmldnet audit-manuscript path/to/Manuscript.docx --report runs/manuscript-audit.json
```

## Controlled tracking simulation

The seeded simulation uses 120 frames at 30 Hz, two moving lanes, and 29 randomly dropped observations. Each surviving observation has lateral noise with a standard deviation of 0.008 image widths plus smaller per-point noise. The simulation allows confirmation after one hit.

| Measure | Frame detections | Kalman outputs |
|---|---:|---:|
| Continuity across 238 known links | 172/238 (72.3%) | 238/238 (100.0%) |
| Mean frame-to-frame lateral motion error, in image widths | 0.009645 | 0.000726 |
| Track identity changes | — | 0 |

Evaluate continuity and motion error together. The motion error uses pairs for which the mode supplied both matching lane outputs, so coverage differs by mode. The experiment isolates filter behavior under generated observations.

```console
rmldnet simulate-tracking --seed 42 --report runs/synthetic-tracking.json
```

## Compact model training on artificial scenes

The fixture generated four frames per partition, with distinct acquisitions for training, validation, and testing. A 20-epoch CPU run with seed 42 and batch size two obtained test lane-instance F1 of 0.667 at IoU 0.5 and pixel F1 of 0.595 at probability threshold 0.45. It matched four of eight annotated lanes with zero false positives. The evaluation exported side-by-side comparisons with one missed lane in each frame. This run checks data preparation, optimization, checkpoint loading, instance decoding, and failure-case export using generated imagery.

## Full Swin B forward and packaging verification

The full configuration ran at 800 × 320 on a Windows Intel Core i5-5300U with two PyTorch CPU threads. It contains 87,316,605 trainable parameters. Five batch-one timings with random weights and an artificial frame had median latency of 11.73 s while other local verification jobs were running. That interval checks the full path on the available CPU under load and cannot estimate steady-state GPU throughput. The Streamlit startup health check returned HTTP 200. The CPU test suite passed 29 tests and skipped the CUDA-only check. The source distribution and wheel both built.

## Compact model pilot on real TuSimple frames

The audited subset uses eight training, four validation, and four test frames from separate clips. The compact model ran for 24 CPU epochs at 160 × 96 and selected the epoch 19 checkpoint by validation loss. On the four test frames, it matched zero of 15 lane instances at IoU 0.5 and had pixel F1 of 0.081 at threshold 0.45. The native TuSimple protocol reported point accuracy of 0.1116, FP rate of 0.25 and FN rate of 1.0, with zero images above the 200 ms runtime limit. Each score applies to the fixed four-frame subset. Both protocols and the full-architecture CPU pilot use the same published subset preparation instructions. [Swin-B pilot protocol](reproduce-swin-b-pilot.md)

## Evidence required for real-data results

The original hardware logs, model weights, predictions and split manifests were unavailable during this implementation. Dataset-scale results for TuSimple, CULane, BDD100K and FoggyLane require the complete labeled splits and separate training runs. The training and evaluation workflows generate new results once the labeled partitions and hardware are available. Before building a comparative manuscript table, freeze the dataset protocol and record matched upstream revisions, task-specific metric definitions and real seed replicates.
