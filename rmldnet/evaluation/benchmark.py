"""Warmup, synchronized inference latency, and architecture measurements."""

import platform
import sys
from time import perf_counter

import numpy as np
import torch

from ..inference.media import overlay


def percentiles(observations):
    return {
        name: float(value)
        for name, value in zip(
            ("p50", "p90", "p95", "p99"), np.percentile(observations, (50, 90, 95, 99))
        )
    }


def process_peak_rss():
    """Return the operating system's process lifetime high-water mark in bytes."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class ProcessMemory(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "peak_working_set",
                    "working_set",
                    "peak_paged",
                    "paged",
                    "peak_nonpaged",
                    "nonpaged",
                    "pagefile",
                    "peak_pagefile",
                )
            ]

        info = ProcessMemory()
        info.size = ctypes.sizeof(info)
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        query = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD]
        return (
            info.peak_working_set
            if query(kernel.GetCurrentProcess(), ctypes.byref(info), info.size)
            else None
        )
    import resource

    factor = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * factor


def benchmark(
    predictor,
    images,
    repetitions=30,
    warmup=5,
    *,
    tracking=False,
    fps=30.0,
    render=False,
    profile=False,
):
    if not images or min(repetitions, fps) <= 0 or warmup < 0:
        raise ValueError(
            "Provide inputs, positive frame rate and repetitions, and nonnegative warmup"
        )
    if tracking and len(images) != 1:
        raise ValueError("Sequential tracking benchmark requires batch size one")
    tracker = predictor.new_tracker() if tracking else None
    latencies, stage_records = [], []
    cuda = predictor.device.type == "cuda"
    for index in range(warmup + repetitions):
        if index == warmup:
            if tracker:
                tracker.reset()
            if cuda:
                torch.cuda.reset_peak_memory_stats(predictor.device)
        start = perf_counter()
        if tracker is not None:
            row = [predictor.predict(images[0], tracker=tracker, timestamp=index / fps)]
        else:
            row = predictor.predict_batch(images)
        if render:
            for result in row:
                overlay(result.enhanced, result.lanes)
        predictor.sync()
        elapsed = (perf_counter() - start) * 1000
        if index >= warmup:
            latencies.append(elapsed)
            stage_records.extend(item.stages_ms for item in row)
    params = sum(p.numel() for p in predictor.model.parameters())
    parameter_bytes = sum(p.numel() * p.element_size() for p in predictor.model.parameters())
    result = {
        "model": predictor.config.model.name,
        "device": str(predictor.device),
        "backend": torch.cuda.get_device_name(predictor.device) if cuda else platform.processor(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
        "batch_size": len(images),
        "input_size": [predictor.config.data.height, predictor.config.data.width],
        "source_sizes": [list(image.shape[:2]) for image in images],
        "warmup": warmup,
        "repetitions": repetitions,
        "tracking": tracking,
        "defog_bypassed": predictor.bypass_defog,
        "overlay_included": render,
        "disk_and_video_encoding_included": False,
        "parameters": params,
        "parameter_bytes": parameter_bytes,
        "batch_ms": percentiles(latencies),
        "stage_mean_ms_per_image": {
            name: float(np.mean([stages[name] for stages in stage_records]))
            for name in stage_records[0]
        },
        "images_per_second": 1000 * len(images) / float(np.mean(latencies)),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(predictor.device)
        if cuda
        else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(predictor.device)
        if cuda
        else None,
        "process_lifetime_peak_rss_bytes": process_peak_rss(),
    }
    # The separate breakdown is excluded from throughput and percentile samples.
    # GPU synchronization between restoration and the detector would bias those estimates.
    broken_down = []
    if tracker:
        tracker.reset()
    for index in range(min(10, repetitions)):
        breakdown = (
            [
                predictor.predict(
                    images[0], tracker=tracker, timestamp=index / fps, split_timing=True
                )
            ]
            if tracker
            else predictor.predict_batch(images, split_timing=True)
        )
        broken_down.extend(item.stages_ms for item in breakdown)
    result["synchronized_substage_mean_ms"] = {
        stage: float(np.mean([item[stage] for item in broken_down])) for stage in ("defog", "model")
    }
    if profile:
        shape = (len(images), 3, predictor.config.data.height, predictor.config.data.width)
        sample = torch.zeros(shape, device=predictor.device)
        with (
            torch.inference_mode(),
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True
            ) as trace,
        ):
            predictor.model(sample, bypass_defog=predictor.bypass_defog)
        result["profiled_flops_partial"] = sum(event.flops for event in trace.key_averages())
    return result
