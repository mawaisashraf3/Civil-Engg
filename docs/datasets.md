# Dataset preparation

Paths in YAML are relative to the working directory. Image paths inside annotations are relative to `data.root`. Keep licensed imagery and annotations in local storage. Run the integrity audit before training.

```console
rmldnet audit-data --config configs/tusimple.yaml --hash-images --report runs/tusimple-integrity.json
```

## TuSimple

Download the lane archives and official test labels from the benchmark links. Extract the `clips` hierarchy and reconcile it with each `raw_file` path. Preserve the official test whitelist. The JSON-lines format uses `lanes`, `h_samples`, and `raw_file`. Negative x values identify unavailable samples. Set separate train/validation manifests or multiple files per split as appropriate for your documented split. Holding out `label_data_0601.json` is one possible group-based choice if it matches the intended protocol. Save the exact manifest hashes with the study. The default application processes annotated frames independently. [TuSimple data and evaluation guide](https://github.com/TuSimple/tusimple-benchmark/blob/master/doc/lane_detection/guideline.md).

## CULane

Extract the driver folders, list files and `.lines.txt` labels into the same root. Use official `train_gt.txt`, `val_gt.txt` and `test.txt`, or list the nine scenario test files in the `test` manifest value instead of the aggregate. Each list line begins with the image path. The annotation path has the same stem with `.lines.txt`. Empty annotation files represent labeled negatives. Clip directories identify acquisition groups. To run author scoring, export to a directory matching the image tree and use the upstream evaluator with the same image dimensions, categories and line width. [CULane](https://xingangpan.github.io/projects/CULane.html) · [SCNN evaluation code](https://github.com/XingangPan/SCNN).

## BDD100K

Obtain the images and **lane marking** annotation release. Use either an array of Scalabel frames or a Scalabel object with a `frames` key. For basename-only annotations, wrap each split and add an image prefix relative to the configured root.

```json
{
  "image_prefix": "images/100k/train",
  "frames": [
    {"name": "example.jpg", "labels": [{"category": "lane", "poly2d": [{"vertices": [[5,6],[7,8]], "types": "LL"}]}]}
  ]
}
```

The adapter handles line and cubic segments. Each image is treated as an independent sample unless supplied with clip provenance, frame index and a timestamp in seconds. A test partition without public lane labels requires benchmark submission or a declared, group-disjoint holdout from labeled data. Report the holdout as a separate protocol. [BDD100K format](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst) · [BDD100K data site](https://www.bdd100k.com/).

## FoggyLane

Obtain the release with acquisition metadata from the dataset authors. Their paper describes CULane and TuSimple annotation formats, 1,423 images and a 2:1 train/test partition. The citation does not establish availability of the original RMLDNet manifests. Use an original drive or source-video ID and keep all its frames in one partition. Preserve the release's test partition where source IDs support that division. Reserve validation groups from the release's training data. If source drives cross the original partitions, publish a separate train/validation/test protocol and label it as such. [FoggyLane paper](https://arxiv.org/abs/2504.06121).

The local manifest accepts one JSON object per image. Paths and coordinates are relative to the dataset and original image respectively. Use `annotation` for CULane text or `lanes` for coordinate arrays. Use `source` for the original acquisition and `group` for each separately initialized contiguous clip. `clean` is optional and must exactly align with its fogged image.

```json
{"image":"drive3/001.jpg","annotation":"drive3/001.lines.txt","group":"drive3/clip1","source":"drive3","frame":1,"timestamp":0.05,"scenario":"curve"}
```

For a combined new corpus, set one manifest in a config and run `rmldnet split --config path/to/corpus.yaml data/foggylane/splits`. The generator partitions acquisition groups with explicit seed and fractions. Inspect scenario counts and preserve the generated manifests. Group identifiers and exact decoded RGB fingerprints catch provenance overlap and byte-reencoded lossless duplicates. Recompressed/cropped variants require provenance or a separate near-duplicate inspection. A sequence test needs consecutive labeled frames. Ordinary detection benchmark frames often do not qualify for tracking claims.

To start from the native TuSimple or CULane release, set the loader name for that format and convert each partition. The provenance JSONL is keyed by `image` and can set `source`, `group`, `frame`, `timestamp`, `scenario`, or `clean`. Then point a FoggyLane configuration at the converted manifests.

```console
rmldnet convert --config path/to/native-fog.yaml --split train --provenance path/to/train-sources.jsonl --require-source data/foggylane/splits/train.jsonl
```

## Official prediction export

```console
rmldnet export-official --config configs/tusimple.yaml --checkpoint runs/tusimple/best.pt runs/tusimple/submission.jsonl
rmldnet export-official --config configs/culane.yaml --checkpoint runs/culane/best.pt runs/culane/predictions
```

Use the original evaluator distributed by each benchmark. The app's shared metrics are explicitly identified by raster resolution, line width and IoU threshold. BDD100K's official lane-marking task additionally distinguishes semantic lane classes. This platform's shared comparator evaluates foreground geometry and instances.
