"""Frame overlays, batch image output, and bounded-memory video processing."""

from fractions import Fraction
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..datasets.preprocessing import read_rgb

COLORS = ((68, 235, 209), (255, 187, 92), (147, 184, 255), (255, 131, 179), (172, 235, 113))


def overlay(image, lanes, thickness=3):
    canvas = image.copy()
    height, width = image.shape[:2]
    for index, lane in enumerate(lanes):
        color = COLORS[(lane.track_id or index) % len(COLORS)]
        if lane.predicted:
            color = tuple(round(value * 0.66) for value in color)
        points = np.rint(lane.points * [width - 1, height - 1]).astype(np.int32)
        cv2.polylines(canvas, [points], False, color, thickness, lineType=cv2.LINE_AA)
        if lane.track_id is not None:
            x, y = points[-1]
            cv2.putText(
                canvas,
                str(lane.track_id),
                (x + 4, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
    return canvas


def encode_png(rgb):
    success, values = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not success:
        raise RuntimeError("PNG encoding failed")
    return values.tobytes()


def process_images(predictor, paths, output, batch_size=1):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(paths), batch_size):
        batch = paths[start : start + batch_size]
        predictions = predictor.predict_batch([read_rgb(path) for path in batch])
        for index, (path, prediction) in enumerate(zip(batch, predictions), start):
            out = output / f"{index:06d}-{Path(path).stem}.png"
            out.write_bytes(encode_png(overlay(prediction.enhanced, prediction.lanes)))
            yield out


class H264Writer:
    def __init__(self, path, fps, shape):
        import av

        self.av = av
        self.container = av.open(str(path), "w", options={"movflags": "faststart"})
        try:
            self.stream = self.container.add_stream(
                "libx264", rate=Fraction(fps).limit_denominator(1001)
            )
            height, width = shape
            self.stream.width = width + width % 2
            self.stream.height = height + height % 2
            self.stream.pix_fmt = "yuv420p"
            self.stream.options = {"preset": "veryfast", "crf": "20"}
        except BaseException:
            self.container.close()
            raise

    def write(self, image):
        height, width = image.shape[:2]
        if height % 2 or width % 2:
            image = cv2.copyMakeBorder(image, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE)
        frame = self.av.VideoFrame.from_ndarray(image, format="bgr24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def release(self):
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()


def process_video(
    predictor,
    source,
    target,
    *,
    tracking=True,
    side_by_side=False,
    progress=None,
    limit=None,
    codec="mp4v",
):
    if limit is not None and limit < 1:
        raise ValueError("Frame limit must be positive")
    if codec != "h264" and len(codec) != 4:
        raise ValueError("Use h264 or a four-character OpenCV codec")
    if Path(source).resolve() == Path(target).resolve():
        raise ValueError("Source and output video paths must differ")
    capture = cv2.VideoCapture(str(source))
    writer = None
    count = 0
    timing = {}
    started = perf_counter()
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video has no usable frame rate")
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        tracker = predictor.new_tracker() if tracking else None
        while limit is None or count < limit:
            ok, bgr = capture.read()
            if not ok:
                break
            original = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            prediction = predictor.predict(original, tracker=tracker, timestamp=count / fps)
            shown = overlay(prediction.enhanced, prediction.lanes)
            if side_by_side:
                shown = np.concatenate((original, shown), axis=1)
            if writer is None:
                path = Path(target)
                path.parent.mkdir(parents=True, exist_ok=True)
                if codec == "h264":
                    writer = H264Writer(path, fps, shown.shape[:2])
                else:
                    writer = cv2.VideoWriter(
                        str(path),
                        cv2.VideoWriter_fourcc(*codec),
                        fps,
                        (shown.shape[1], shown.shape[0]),
                    )
                    if not writer.isOpened():
                        raise ValueError(f"Could not create {target} with {codec}")
            writer.write(cv2.cvtColor(shown, cv2.COLOR_RGB2BGR))
            count += 1
            for name, value in prediction.stages_ms.items():
                timing[name] = timing.get(name, 0.0) + value
            if progress:
                progress(count, total)
        if not count:
            raise ValueError("Video contains no decodable frames")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    seconds = perf_counter() - started
    return {
        "frames": count,
        "source_fps": fps,
        "processing_fps": count / seconds,
        "mean_ms": {name: value / count for name, value in timing.items()},
        "tracking": tracking,
        "output": str(target),
    }
