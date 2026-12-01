"""App charts and image presentation."""

import json

import cv2
import numpy as np
import streamlit as st

from rmldnet.inference.media import encode_png, overlay


def decode_upload(payload):
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("This upload could not be decoded as an image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def image_view(original, prediction):
    rendered = overlay(prediction.enhanced, prediction.lanes)
    left, right = st.columns(2)
    with left:
        st.image(original, caption="Original", width="stretch")
    with right:
        st.image(rendered, caption="Detected lanes", width="stretch")
    lane, latency, confidence = st.columns(3)
    lane.metric("Detected lanes", len(prediction.lanes))
    latency.metric("Processing time", f"{sum(prediction.stages_ms.values()):.1f} ms")
    score = np.mean([item.confidence for item in prediction.lanes]) if prediction.lanes else None
    confidence.metric("Mean lane confidence", f"{score:.0%}" if score is not None else "—")
    with st.expander("Segmentation and enhancement"):
        a, b = st.columns(2)
        a.image(prediction.probability, caption="Lane probability", clamp=True)
        b.image(prediction.enhanced, caption="Enhanced frame")
    st.download_button("Download processed image", encode_png(rendered), "lanes.png", "image/png")


def report_view(report, name="evaluation"):
    if name == "evaluation":
        lanes = report["instances"]
        a, b, c = st.columns(3)
        a.metric("Lane F1", f"{lanes['f1']:.1%}")
        b.metric("Lane precision", f"{lanes['precision']:.1%}")
        c.metric("Lane recall", f"{lanes['recall']:.1%}")
        st.dataframe(report["scenarios"])
        if report.get("temporal"):
            st.write("Temporal stability")
            st.json(report["temporal"])
    elif name == "benchmark":
        a, b, c = st.columns(3)
        a.metric("Throughput", f"{report['images_per_second']:.1f} fps")
        b.metric("Median batch latency", f"{report['batch_ms']['p50']:.1f} ms")
        c.metric("Model parameters", f"{report['parameters']:,}")
        st.bar_chart(report["stage_mean_ms_per_image"])
    with st.expander("Report details"):
        st.json(report)
    st.download_button(
        "Download report",
        json.dumps(report, indent=2),
        f"{name}.json",
        "application/json",
        key=f"download-{name}",
    )
