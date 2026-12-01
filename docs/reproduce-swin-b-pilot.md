# Swin B validation on a TuSimple subset

This pilot runs all Swin-B stages, defogging, multiscale fusion, and the lane head at 800 × 320. It exercises joint optimization, validation checkpoint selection, and held-out evaluation on 16 real frames. The configuration starts with random weights and uses one training epoch, batch size 1, and seed 42. Dataset-scale research requires substantially more training and the full licensed splits.

## Prepare the data

Use the tracked source ZIP or a Git checkout. The preparation script takes the first eight annotated March 13 frames for training, the first four June 1 frames for validation, and the first four official test frames. It fetches individual files through the maintainer-recommended mirror and checks the source manifests and image hashes. Keep the generated manifests and provenance with the run. [TuSimple data guidance](https://github.com/TuSimple/tusimple-benchmark/issues/3)

```console
python scripts/prepare_tusimple_pilot.py --output data/tusimple-pilot
rmldnet audit-data --config configs/tusimple-swin-b-pilot.yaml --hash-images --report runs/tusimple-swin-b-pilot/integrity.json
```

## Train and evaluate

The CPU run uses two PyTorch threads and per-block gradient checkpointing. During the backward pass, each Swin block recomputes intermediates to reduce activation memory. Keep several GB of free memory and disk for the weights and optimizer checkpoints. Select a fresh `training.output` path for an independent run. [Training and recovery](workflows.md)

```console
rmldnet --device cpu --threads 2 train --config configs/tusimple-swin-b-pilot.yaml
rmldnet --device cpu --threads 2 evaluate --config configs/tusimple-swin-b-pilot.yaml --checkpoint runs/tusimple-swin-b-pilot/best.pt --examples runs/tusimple-swin-b-pilot/failure-cases --report runs/tusimple-swin-b-pilot/evaluation.json
rmldnet --device cpu --threads 2 export-official --config configs/tusimple-swin-b-pilot.yaml --checkpoint runs/tusimple-swin-b-pilot/best.pt runs/tusimple-swin-b-pilot/native.jsonl
rmldnet score-tusimple --predictions runs/tusimple-swin-b-pilot/native.jsonl --labels data/tusimple-pilot/test.jsonl --report runs/tusimple-swin-b-pilot/tusimple-score.json
```

## Read the two reports

The shared evaluation uses pixel metrics and one-to-one lane matching at IoU 0.5. The TuSimple protocol separately reports point accuracy and lane false positive and false negative rates at native row samples. It gates frames above 200 ms and can therefore assign zero accuracy on CPU regardless of the predicted lane geometry. The scoreboard preserves measured runtimes and reports how many frames crossed the limit. Report the subset size and model initialization alongside either result. [TuSimple protocol reference](https://github.com/TuSimple/tusimple-benchmark/blob/d1f5ef1b6fff78c92c61864abcc07a9714900360/evaluate/lane.py)
