# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Public rollout tracing adapters, optional when RL Lens is unavailable."""

from . import _SDK_AVAILABLE


if _SDK_AVAILABLE:
    from ._rollout import (
        discard_samples,
        generation_batch,
        seal_generation_batch,
        trace_generation,
        trace_generation_window,
        track_generation_task,
    )
else:
    from . import fallback as _fallback

    generation_batch = _fallback._context
    track_generation_task = _fallback.track_generation_task
    trace_generation_window = trace_generation = _fallback._identity
    seal_generation_batch = discard_samples = _fallback._noop


__all__ = [
    "generation_batch",
    "track_generation_task",
    "seal_generation_batch",
    "trace_generation_window",
    "trace_generation",
    "discard_samples",
]
