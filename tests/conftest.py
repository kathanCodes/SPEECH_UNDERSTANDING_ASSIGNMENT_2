from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "B23CM1063_SPEECH_ASSIGNMENT_2"
PIPELINE = SUBMISSION / "pipeline.py"


def load_pipeline_definitions(*names: str) -> dict:
    """Execute only the named top-level defs/assignments of the submitted pipeline.

    pipeline.py is a Colab export that installs packages and processes audio at
    import time, so it cannot be imported; instead the selected nodes are compiled
    in isolation. This lets the tests compare the library against the exact code
    that produced the submitted results.
    """
    tree = ast.parse(PIPELINE.read_text(encoding="utf-8"))
    wanted = []
    for node in tree.body:
        is_def = isinstance(node, ast.FunctionDef) and node.name in names
        is_assign = isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        )
        if is_def or is_assign:
            wanted.append(node)
    found = {getattr(n, "name", None) or n.targets[0].id for n in wanted}
    missing = set(names) - found
    assert not missing, f"not found in pipeline.py: {missing}"
    import librosa

    namespace: dict = {"np": np, "librosa": librosa}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(PIPELINE), "exec"), namespace)
    return namespace


@pytest.fixture(scope="session")
def speechlike() -> tuple[np.ndarray, int]:
    """4 s of a deterministic, harmonically rich, amplitude-modulated signal with noise."""
    sr = 16_000
    t = np.arange(4 * sr) / sr
    rng = np.random.default_rng(7)
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voiced = sum(np.sin(k * phase) / k for k in range(1, 8))
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))
    y = 0.3 * envelope * voiced + 0.01 * rng.standard_normal(len(t))
    return y.astype(np.float32), sr
