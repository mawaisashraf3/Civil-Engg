# Experimental data and results

These files contain derived model outputs, experiment summaries, training histories, and integrity reports. Paths specific to the original workstation were removed from the verification exports. The reported measurements and split fingerprints were preserved.

## Paired foreground-weight study

| Artifact | Contents |
| --- | --- |
| [Foreground weighting](foreground-weight.json) | Six paired runs with configuration, validation and test metrics, and training history |
| [Dense baselines](dense-baselines.json) | Local U-Net and SCNN results for seed 42 |
| [Compact CPU benchmark](compact-cpu.json) | Batch-one latency distribution, model size, and partial FLOP counts |

[Reproduction instructions](../docs/foreground-weight-study.md) · [Plot](../figures/experiments/foreground-weight.png) · [Plot script](../scripts/plot_foreground_weight.py)

## Real-image TuSimple pilots

| Configuration | Split audit | Training history | Shared evaluation | Native TuSimple |
| --- | --- | --- | --- | --- |
| Compact, 160 × 96 | [Audit](verification/compact-pilot-integrity.json) | [History](verification/compact-pilot-history.json) | [Evaluation](verification/compact-pilot-evaluation.json) | [Score](verification/compact-pilot-tusimple-score.json) |
| Full Swin-B, 800 × 320 | [Audit](verification/swin-b-integrity.json) | [History](verification/swin-b-history.json) | [Evaluation](verification/swin-b-evaluation.json) | [Score](verification/swin-b-tusimple-score.json) |

[Pilot source provenance](verification/tusimple-pilot-provenance.json) · [Compact native predictions](verification/compact-pilot-predictions.jsonl) · [Swin-B native predictions](verification/swin-b-predictions.jsonl)

[Full Swin-B CPU forward timing](verification/swin-b-cpu.json) · [Full pilot configuration](../configs/tusimple-swin-b-pilot.yaml) · [Pilot procedure](../docs/reproduce-swin-b-pilot.md)

## Additional verification

| Artifact | Scope |
| --- | --- |
| [Synthetic lane evaluation](verification/fixture-evaluation.json) | End-to-end detector scoring on generated images |
| [Synthetic tracking](verification/synthetic-tracking.json) | Controlled lane continuity and motion under injected noise and dropouts |
| [Ablation smoke run](verification/ablation-smoke.json) | Experiment runner verification with small fixture data |
| [Operating-point sensitivity](verification/manuscript-sensitivity.json) | Fixed-checkpoint threshold and component sensitivity records |
| [Manuscript arithmetic audit](verification/manuscript-audit.json) | Checks of published-table arithmetic using the printed metric values |

[Validation and interpretation notes](../docs/results.md)

## Source data

Retrieve roadway imagery and annotations from the original releases. The repository provides dataset configuration, a pilot preparation script, and derived research records. Benchmark imagery and labels follow their respective release terms. The R1 manuscript figures are available in their own archive.

[Dataset acquisition and formats](../docs/datasets.md) · [R1 figure manifest](../figures/original_14/manifest.json)
