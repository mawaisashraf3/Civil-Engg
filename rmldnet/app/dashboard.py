"""Local training controls and research reports."""

from dataclasses import replace
from pathlib import Path

import streamlit as st

from rmldnet.app.visualization import decode_upload, report_view
from rmldnet.config import load_config
from rmldnet.datasets import read_splits
from rmldnet.datasets.integrity import check_splits
from rmldnet.evaluation.benchmark import benchmark
from rmldnet.evaluation.runner import evaluate
from rmldnet.models import BASELINES
from rmldnet.training.trainer import train


def dashboard(predictor, checkpoint, device):
    evaluation, timing = st.tabs(("Evaluate", "Benchmark"))
    with evaluation:
        location = st.text_input("Dataset YAML path", key="evaluate-config")
        split = st.selectbox("Partition", ["test", "val"])
        sequence = st.checkbox("Use contiguous sequences")
        tracking = st.checkbox("Apply Kalman filter", disabled=not sequence)
        if st.button("Evaluate checkpoint", disabled=not location, type="primary"):
            data = load_config(location).data
            with st.spinner("Evaluating labeled frames"):
                st.session_state["evaluation"] = evaluate(
                    checkpoint,
                    data,
                    split,
                    device,
                    sequence,
                    tracking and sequence,
                    threshold=predictor.config.inference.threshold,
                    bypass_defog=predictor.bypass_defog,
                )
        if "evaluation" in st.session_state:
            report_view(st.session_state["evaluation"])
    with timing:
        uploads = st.file_uploader(
            "Benchmark image batch", type=["png", "jpg", "jpeg"], accept_multiple_files=True
        )
        runs = st.number_input("Timed repetitions", min_value=1, max_value=500, value=20)
        include_overlay = st.checkbox("Include overlay rendering", value=True)
        if st.button("Measure inference", disabled=not uploads, type="primary"):
            images = [decode_upload(upload.getvalue()) for upload in uploads]
            with st.spinner("Running warmup and timing"):
                st.session_state["benchmark"] = benchmark(
                    predictor, images, int(runs), 3, render=include_overlay
                )
        if "benchmark" in st.session_state:
            report_view(st.session_state["benchmark"], "benchmark")


def training_page(device):
    location = st.text_input("Training YAML path", key="train-config")
    if not location:
        st.info("Enter a local configuration with dataset manifests to manage training.")
        return
    config = load_config(location)
    models = ["rmldnet", *sorted(BASELINES)]
    selected = st.selectbox(
        "Architecture", models, index=models.index(config.model.name), key=f"model:{location}"
    )
    if selected != config.model.name:
        config = replace(config, model=replace(config.model, name=selected, pretrained=False))
    st.write(
        f"**{config.model.name.upper()}** · {config.data.name} · {config.training.epochs} epochs"
    )
    st.caption(f"Run directory {Path(config.training.output).resolve()}")
    if st.button("Verify dataset"):
        audit = check_splits(read_splits(config.data), config.data.root, hash_images=True)
        st.json(audit)
    with st.expander("Training configuration"):
        st.json(config.to_dict())
    training = st.columns(2)
    with training[0]:
        batch = st.number_input("Batch size", min_value=1, value=config.training.batch_size)
    with training[1]:
        epochs = st.number_input("Epochs", min_value=1, value=config.training.epochs)
    config = replace(
        config, training=replace(config.training, batch_size=int(batch), epochs=int(epochs))
    )
    resume = st.text_input("Resume checkpoint path (optional)")
    initialize = st.text_input("Initialize weights from checkpoint (optional)")
    if st.button("Run training", type="primary"):
        progress = st.progress(0.0, text="Preparing dataset and model")

        def update(row):
            progress.progress(
                row["epoch"] / config.training.epochs,
                text=f"Epoch {row['epoch']} · validation loss {row['val']['loss']:.4f}",
            )

        history = train(config, device, resume or None, initialize or None, update)
        st.session_state["history"] = history
    if "history" in st.session_state:
        rows = st.session_state["history"]
        st.line_chart(
            {
                "Train": [row["train"]["loss"] for row in rows],
                "Validation": [row["val"]["loss"] for row in rows],
            }
        )
        st.dataframe(
            [
                {
                    "Epoch": row["epoch"],
                    "Training loss": row["train"]["loss"],
                    "Validation loss": row["val"]["loss"],
                }
                for row in rows
            ]
        )
