import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cv2

from rmldnet.config import load_config
from rmldnet.datasets.preprocessing import read_rgb
from rmldnet.demo import prepare_demo
from rmldnet.evaluation.benchmark import benchmark
from rmldnet.evaluation.runner import evaluate, tracking_comparison
from rmldnet.inference.media import process_images, process_video
from rmldnet.inference.predictor import Predictor
from rmldnet.training.trainer import train


def test_train_resume_evaluate_and_media(fixture_path, tmp_path):
    config = load_config(fixture_path)
    config = replace(config, training=replace(config.training, epochs=1))
    history = train(config, "cpu")
    checkpoint = Path(config.training.output) / "latest.pt"
    assert checkpoint.exists() and history[0]["val"]["loss"] > 0
    config = replace(config, training=replace(config.training, epochs=2))
    resumed = train(config, "cpu", checkpoint)
    assert len(resumed) == 2
    assert resumed[0] == history[0]

    result = evaluate(checkpoint, config.data, device="cpu")
    assert result["frames"] == 4
    comparison = tracking_comparison(checkpoint, config.data, device="cpu")
    assert comparison["kalman"]["temporal"]["frames"] == 4

    predictor = Predictor.from_checkpoint(checkpoint, "cpu")
    images = sorted((fixture_path.parent / "test").glob("*.png"))
    result = benchmark(predictor, [read_rgb(images[0])], repetitions=2, warmup=1, render=True)
    assert result["images_per_second"] > 0 and result["parameters"] > 0
    processed = list(process_images(predictor, images, tmp_path / "processed", batch_size=2))
    assert len(processed) == 4 and processed[0].stat().st_size > 0

    source, target = tmp_path / "source.mp4", tmp_path / "target.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 20, (96, 64))
    assert writer.isOpened()
    for image in images:
        writer.write(cv2.cvtColor(read_rgb(image), cv2.COLOR_RGB2BGR))
    writer.release()
    result = process_video(predictor, source, target, side_by_side=True)
    assert result["frames"] == 4 and target.stat().st_size > 0
    capture = cv2.VideoCapture(str(target))
    try:
        ok, frame = capture.read()
        assert ok and frame.shape == (64, 192, 3)
    finally:
        capture.release()

    h264_output = tmp_path / "browser.mp4"
    report = process_video(predictor, source, h264_output, limit=2, codec="h264")
    assert report["frames"] == 2 and h264_output.stat().st_size > 0


def test_demo_reuses_run_and_loads_sample(fixture_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    config = load_config(fixture_path)
    config = replace(config, training=replace(config.training, epochs=1))
    fixture_path.write_text(json.dumps(config.to_dict()), encoding="utf8")
    result = prepare_demo(fixture_path.parent, "cpu")
    checkpoint = Path(result["checkpoint"])
    modified = checkpoint.stat().st_mtime_ns
    assert prepare_demo(fixture_path.parent, "cpu") == result
    assert checkpoint.stat().st_mtime_ns == modified
    assert json.loads(Path(result["report"]).read_text(encoding="utf8"))["frames"] == 4

    monkeypatch.setenv("RMLDNET_CHECKPOINT", result["checkpoint"])
    monkeypatch.setenv("RMLDNET_DEMO_IMAGE", result["sample"])
    script = Path(__file__).resolve().parents[1] / "rmldnet" / "app" / "main.py"
    app = AppTest.from_file(script, default_timeout=15).run()
    assert not app.exception
    assert "Synthetic demo image" in [item.value for item in app.caption]
    assert any(metric.label == "Detected lanes" for metric in app.metric)


def test_packaged_app_help_with_legacy_console_encoding():
    output = subprocess.run(
        [sys.executable, "-c", "from rmldnet.app.launch import main; main(['--help'])"],
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        capture_output=True,
        check=True,
    )
    assert b"server.address" in output.stdout


def test_streamlit_start_and_navigation(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("RMLDNET_CHECKPOINT", raising=False)
    script = Path(__file__).resolve().parents[1] / "rmldnet" / "app" / "main.py"
    app = AppTest.from_file(script, default_timeout=15).run()
    assert not app.exception
    assert "trained checkpoint" in app.info[0].value
    app.radio[0].set_value("Train").run()
    assert not app.exception
    assert any(title.value == "Model training" for title in app.title)
    assert "dataset manifests" in app.info[0].value
