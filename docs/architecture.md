# Architecture and objectives

```mermaid
flowchart LR
  I[RGB road frame] --> D[Atmospheric restoration]
  D --> E[Swin B encoder]
  D -- Transmission --> F[Multiscale feature fusion]
  E -- Strides 4 8 16 32 --> F
  F --> H[Foreground centerline and embeddings]
  H --> C[Instance clustering and lane geometry]
  C --> K[Kalman association and tracking]
  H --> L[Training objectives]
  D --> L
```

The published Swin-B backbone uses dimensions 128, 256, 512 and 1024, stage depths 2, 2, 18 and 2, and 7 × 7 shifted windows. `models/swin_encoder.py` exposes four feature levels. The `swin_t` and `compact` variants support memory-limited experiments. The main research configuration takes 800 × 320 RGB images. torchvision's default Swin-B initialization uses ImageNet-1K weights. The code accepts a compatible local checkpoint through `--initialize`. Reproducing the manuscript's ImageNet-22K initialization requires its exact checkpoint and conversion provenance. [Swin paper](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html) · [Torchvision weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.swin_b.html).

## Visibility and multiscale fusion

An atmospheric estimator predicts per-pixel transmission `t = 0.15 + 0.85 sigmoid(z)`, global RGB airlight `A = sigmoid(a)`, and a spatial restoration gate `g = sigmoid(v)`. The scattering observation is `I = Jt + A(1−t)`. The output is `Ĩ = I + g(clip(A + (I−A)/t, 0, 1) − I)`. Raw transmission is resized into the pyramid and used to predict a per-location softmax over levels. Each level is multiplied by its weight times the level count before concatenation. Zero initialization starts at equal weighting. Set `visibility_fusion: false` to isolate this addition. The defog bypass turns off restoration and uses equal level weights for the same frozen checkpoint.

The lateral projections aggregate `P_i = W_i C_i + resize(P_{i+1})`. The implementation refines and resizes each level to stride 4 before concatenation. An FPN-disabled model projects the deepest level directly. A depthwise separable head produces foreground logits, centerline logits, and a dense embedding. Decoding seeds clusters using foreground and centerline confidence, refines each embedding prototype, and averages x positions per image row. The thin-curve representation can merge branches in intersecting lanes and can bridge gaps between disconnected marks. [FPN paper](https://openaccess.thecvf.com/content_cvpr_2017/html/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.html).

## Training objective

`L = α L_det + β L_inst + γ L_IoU + λ L_restore`. The defaults are 1.0, 0.5, 0.5, and 0.2.

- `L_det` adds binary cross-entropy and Dice for foreground, with an additional quarter-weight centerline BCE plus Dice.
- `L_inst` measures the mean squared hinge outside an intra-lane radius of 0.4 and inside an inter-lane separation of 2.5. A 0.001 centroid norm penalty restrains drift.
- `L_IoU` is one minus smoothed soft intersection over union on the foreground map.
- `L_restore` combines atmospheric reprojection, transmission smoothness, paired image and vertical gradient errors, and synthetic transmission, airlight, and gate supervision. Synthetic restoration pretraining freezes the encoder, decoder, and lane head. FoggyLane joint adaptation uses training labels and any supplied aligned clear pairs. Reprojection of unpaired imagery is weakly identifying, so detection supervision and an initialization checkpoint matter.
- Baseline variants use the same lane supervision and local proposal/structural penalties where appropriate.

The differentiable model and losses support backward propagation. Instance clustering, one-to-one evaluation and Kalman tracking operate on decoded outputs after the forward pass.

## Temporal inference

For normalized image coordinates, let `q = 0.85 − y` and `x(q) = p + hq + kq²/2`. The state is `[p,h,k,k_dot]`. Heading is represented as image-plane slope. Curvature and its rate are image-plane quantities. Observations are least-squares estimates of the first three coefficients. The transition is identity plus `F[2,3] = Δt`. Observation matrix `H` is the first three rows of the 4 × 4 identity. Process covariance is `diag([0.001,0.008,0.025,0.09]) × Δt`. Measurement covariance is `diag([0.012,0.06,0.2])/max(confidence,0.1)`. Initialization uses zero curvature rate and diagonal covariance `[0.04,0.15,0.5,0.5]`.

The tracker uses one-to-one Hungarian assignment with a 11.345 squared Mahalanobis gate and overlapping y-support. The correction uses the Joseph covariance update. Detections with confidence below 0.5 cannot initialize tracks. Two matched frames confirm a track. Confirmed tracks survive four misses and lose 15% confidence per miss. A gap above 0.5 s clears active tracks. Temporal evaluation creates a tracker per clip. The default values are explicit starting settings for a validation sweep. [Kalman filter](https://doi.org/10.1115/1.3662552).

## Package interfaces

| Module | Entry points |
|---|---|
| `config` | `load_config`, `parse_config` |
| `models` | `build_model(ModelConfig)` |
| `datasets` | `read_splits(DataConfig)`, `LaneDataset`, `check_splits` |
| `training` | `train(config, device_name, resume, initialize)`, `criterion` |
| `inference` | `Predictor.from_checkpoint`, `predict_batch`, `new_tracker`, `process_video` |
| `evaluation` | `evaluate`, `tracking_comparison`, `benchmark`, `domain_test`, `reproducible_grid` |
| `app` | `rmldnet-app` |

`Predictor` accepts RGB uint8 arrays and returns probability maps at source resolution and lanes in normalized coordinates. A tracker takes timestamps in seconds. Use a fresh tracker per camera session or video. Checkpoints are loaded in PyTorch weights-only mode.
