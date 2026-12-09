"""Loopback-only measurement fixture for the production FastAPI application."""

import psutil
import torch

from project1_api.app import create_app

app = create_app()


@app.get("/_benchmark/resources", include_in_schema=False)
def resources(reset: bool = False):
    if reset and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    return {"rss_bytes": psutil.Process().memory_info().rss, "torch_threads": torch.get_num_threads(),
            "allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            "reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0}
