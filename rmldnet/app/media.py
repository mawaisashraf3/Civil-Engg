"""Interactive image, video and browser camera workflows."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

import cv2
import streamlit as st

from rmldnet.app.visualization import decode_upload, image_view
from rmldnet.inference.media import overlay, process_video


def images(predictor, demo_image=None):
    upload = st.file_uploader("Road image", type=["png", "jpg", "jpeg", "webp", "bmp"])
    if upload is not None:
        image = decode_upload(upload.getvalue())
        image_view(image, predictor.predict(image))
    elif demo_image:
        st.caption("Synthetic demo image")
        image = decode_upload(Path(demo_image).read_bytes())
        image_view(image, predictor.predict(image))


def videos(predictor):
    upload = st.file_uploader("Road video", type=["mp4", "mov", "avi", "mkv"])
    track = st.checkbox("Track lanes between frames", value=True)
    side = st.checkbox("Include original beside processed video", value=True)
    limit = st.number_input("Frame limit (0 processes all frames)", min_value=0, value=0)
    if upload is not None and st.button("Process video", type="primary"):
        with TemporaryDirectory(prefix="rmldnet-") as temporary:
            folder = Path(temporary)
            source = folder / f"source{Path(upload.name).suffix.lower()}"
            source.write_bytes(upload.getvalue())
            result = folder / "lanes.mp4"
            bar = st.progress(0)

            def progress(frames, total):
                target = min(total, limit) if total and limit else total or limit
                if target:
                    bar.progress(min(1.0, frames / target), text=f"{frames} frames")

            stats = process_video(
                predictor,
                source,
                result,
                tracking=track,
                side_by_side=side,
                limit=int(limit) or None,
                progress=progress,
                codec="h264",
            )
            st.session_state["video"] = (result.read_bytes(), stats)
            bar.progress(1.0, text="Video ready")
    if "video" in st.session_state:
        video, stats = st.session_state["video"]
        a, b = st.columns(2)
        a.metric("Frames processed", stats["frames"])
        b.metric("Processing throughput", f"{stats['processing_fps']:.1f} fps")
        st.caption("The MP4 download contains processed video frames.")
        st.video(video)
        st.download_button("Download processed video", video, "lanes.mp4", "video/mp4")


def camera(predictor, model_key):
    try:
        import av
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
    except ImportError:
        st.info("Install the camera extra to enable browser camera processing.")
        return
    tracking = st.checkbox("Track lanes", value=True)
    compare = st.checkbox("Show original beside detection", value=False)
    st.caption(
        "Allow camera access in your browser. Remote sessions require HTTPS and WebRTC connectivity."
    )

    class CameraProcessor:
        def __init__(self):
            self.tracker = predictor.new_tracker() if tracking else None
            self.lock = Lock()
            self.last_time = None

        def recv(self, frame):
            import numpy as np

            image = frame.to_ndarray(format="rgb24")
            with self.lock:
                timestamp = float(frame.time) if frame.time is not None else monotonic()
                if self.last_time is not None and timestamp <= self.last_time:
                    self.last_time = None
                    if self.tracker:
                        self.tracker.reset()
                self.last_time = timestamp
                prediction = predictor.predict(image, tracker=self.tracker, timestamp=timestamp)
            canvas = overlay(prediction.enhanced, prediction.lanes)
            if compare:
                canvas = np.concatenate((image, canvas), axis=1)
            return av.VideoFrame.from_ndarray(
                cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), format="bgr24"
            )

    webrtc_streamer(
        key=f"camera-{model_key}-{tracking}-{compare}",
        mode=WebRtcMode.SENDRECV,
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=CameraProcessor,
        async_processing=False,
    )
