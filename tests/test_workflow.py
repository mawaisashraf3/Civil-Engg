from dataclasses import replace
from pathlib import Path

import cv2

from rmldnet.config import load_config
from rmldnet.datasets.preprocessing import read_rgb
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
