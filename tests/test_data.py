import json

import pytest

from rmldnet.config import DataConfig, load_config
from rmldnet.datasets import read_splits
from rmldnet.datasets.integrity import check_splits, group_split
from rmldnet.datasets.preprocessing import LaneDataset, rasterize
from rmldnet.datasets.records import Record, root_path


def test_tusimple(tmp_path):
    manifest = tmp_path / "train.json"
    item = {"raw_file": "clips/date/clip/20.jpg", "lanes": [[-2, 8, 9]], "h_samples": [1, 2, 3]}
    manifest.write_text(json.dumps(item))
    config = DataConfig(root=str(tmp_path), manifests={"train": str(manifest)})
    record = read_splits(config)["train"][0]
    assert record.lanes == (((8.0, 2.0), (9.0, 3.0)),)
    assert record.group == "clips/date/clip"
    assert record.frame == 20


def test_culane(tmp_path):
    image = tmp_path / "driver" / "clip"
    image.mkdir(parents=True)
    (image / "1.lines.txt").write_text("10 5 11 6 12 7\n")
    manifest = tmp_path / "list.txt"
    manifest.write_text("/driver/clip/1.jpg /unused.png 0 1 0 0")
    record = read_splits(DataConfig("culane", str(tmp_path), {"train": str(manifest)}))["train"][0]
    assert len(record.lanes[0]) == 3
    assert record.group == "driver/clip"


def test_bdd100k(tmp_path):
    manifest = tmp_path / "bdd.json"
    manifest.write_text(
        json.dumps(
            {
                "image_prefix": "images/100k/train",
                "frames": [
                    {
                        "name": "image.jpg",
                        "videoName": "clip",
                        "frameIndex": 7,
                        "attributes": {"weather": "foggy"},
                        "labels": [
                            {
                                "category": "lane",
                                "poly2d": [
                                    {"vertices": [[1, 2], [2, 4], [3, 5], [5, 8]], "types": "LCCC"}
                                ],
                            },
                            {"category": "car", "box2d": {"x1": 0}},
                        ],
                    }
                ],
            }
        )
    )
    record = read_splits(DataConfig("bdd100k", str(tmp_path), {"train": str(manifest)}))["train"][0]
    assert record.image == "images/100k/train/image.jpg"
    assert len(record.lanes[0]) == 13
    assert record.scenario == "foggy"


def test_foggylane(tmp_path):
    manifest = tmp_path / "fog.jsonl"
    (tmp_path / "01.lines.txt").write_text("4 3 9 10")
    manifest.write_text(
        json.dumps(
            {"image": "01.jpg", "annotation": "01.lines.txt", "group": "clip", "source": "drive"}
        )
    )
    result = read_splits(DataConfig("foggylane", str(tmp_path), {"train": str(manifest)}))
    assert result["train"][0].lanes[0][-1] == (9.0, 10.0)
    assert result["train"][0].source == "drive"


def test_group_split_and_path_validation():
    records = [
        Record(f"{group}/{i}.jpg", [], group) for group in ("a", "b", "c", "d") for i in range(3)
    ]
    first = group_split(records, seed=7)
    assert first == group_split(records, seed=7)
    group_sets = [set(record.group for record in split) for split in first.values()]
    assert sum(map(len, group_sets)) == len(set.union(*group_sets))
    with pytest.raises(ValueError, match="escapes"):
        root_path("data", "../other.jpg")


def test_duplicate_pixels(fixture_path):
    config = load_config(fixture_path)
    splits = read_splits(config.data)
    tr, te = (root_path(config.data.root, splits[s][0].image) for s in ("train", "test"))
    te.write_bytes(tr.read_bytes())
    report = check_splits(splits, config.data.root, hash_images=True)
    assert any("pixels overlap" in issue for issue in report["errors"])


def test_raster_and_batch(fixture_path):
    config = load_config(fixture_path)
    splits = read_splits(config.data)
    data = LaneDataset(splits["train"], config.data, train=True, force_fog=True)
    first = data[0]
    assert first["image"].shape == (3, 64, 96)
    assert first["synthetic"] and first["paired"]
    assert (first["transmission"] < 1).any()
    assert first["instances"].max() == 2
    mask, center = rasterize([], (10, 10), 3)
    assert not mask.any() and not center.any()
