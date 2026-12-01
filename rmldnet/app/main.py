"""Streamlit entry point for interactive lane perception."""

import os
from pathlib import Path

import streamlit as st
import torch

from rmldnet.app.dashboard import dashboard, training_page
from rmldnet.app.media import camera, images, videos
from rmldnet.inference.predictor import Predictor

STYLE = """
<style>
:root {color-scheme:dark;}
.stApp {background:#10171c;}
[data-testid="stSidebar"] {background:#131e24;border-right:1px solid #28383d;}
[data-testid="stMetric"] {border:1px solid #324248;border-radius:12px;padding:14px 18px;}
[data-testid="stHeader"] {background:#10171c;}
h1,h2,h3 {letter-spacing:-0.035em;}
</style>
"""


@st.cache_resource(max_entries=2)
def load_predictor(path, modified, device, threshold, bypass_defog):
    return Predictor.from_checkpoint(path, device, threshold, bypass_defog)


def main():
    st.set_page_config(page_title="RMLDNet", page_icon="🛣️", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    with st.sidebar:
        st.title("RMLDNet")
        page = st.radio(
            "Workspace",
            ("Image", "Video", "Camera", "Evaluate", "Train"),
            label_visibility="collapsed",
        )
        device = st.selectbox("Compute device", ("auto", "cpu", "cuda"))
        checkpoint = st.text_input("Checkpoint path", value=os.getenv("RMLDNET_CHECKPOINT", ""))
        threshold = st.slider("Lane threshold", 0.10, 0.90, 0.45, 0.01)
        bypass = st.toggle("Bypass defogging", value=False)
        st.caption("Select a checkpoint to choose its trained architecture.")
    titles = {
        "Image": "Image lane detection",
        "Video": "Video lane tracking",
        "Camera": "Live camera",
        "Evaluate": "Evaluation and benchmarks",
        "Train": "Model training",
    }
    st.title(titles[page])
    try:
        if page == "Train":
            training_page(device)
            return
        if not checkpoint:
            st.info("Enter a trained checkpoint path to start.")
            return
        path = Path(checkpoint).expanduser().resolve()
        modified = path.stat().st_mtime_ns
        key = f"{path}:{modified}:{device}:{threshold}:{bypass}"
        if st.session_state.get("predictor_key") != key:
            for field in ("video", "evaluation", "benchmark"):
                st.session_state.pop(field, None)
            st.session_state["predictor_key"] = key
        predictor = load_predictor(str(path), modified, device, threshold, bypass)
        st.caption(
            f"{predictor.config.model.name.upper()} · {predictor.device} · "
            f"{predictor.config.data.width} × {predictor.config.data.height}"
        )
        if page == "Image":
            images(predictor, demo_image=os.getenv("RMLDNET_DEMO_IMAGE"))
        elif page == "Video":
            videos(predictor)
        elif page == "Camera":
            camera(predictor, abs(hash(key)))
        else:
            dashboard(predictor, path, device)
    except (ValueError, OSError, RuntimeError) as error:
        st.error(str(error))


if __name__ == "__main__":
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    main()
