# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Ordinary rollout task and sample lifecycle adapters."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable

from relax.utils.agentic_obs.writers import best_effort

from ._rollout_sample import _admit_sample, discard_samples
from ._runtime import current_stage, enabled, inference_context
from ._sample_data import _iter_samples


__all__ = [
    "generation_batch",
    "track_generation_task",
    "seal_generation_batch",
    "trace_generation_window",
    "trace_generation",
    "discard_samples",
]


_GENERATION_BATCH: ContextVar[_GenerationBatch | None] = ContextVar("rl_generation_batch", default=None)


class _GenerationBatch:
    """Observe admitted tasks without waiting for their reward/transfer
    tails."""

    def __init__(self, args: Any, evaluation: bool) -> None:
        self.args = args
        self.evaluation = evaluation
        self.observation = current_stage()
        self.members: dict[int, Any] = {}
        self.pending: set[int] = set()
        self.owners: dict[int, asyncio.Task] = {}
        self.end_time: int | None = None
        self.sealed = False
        self.sample_observations: dict[int, Any] = {}

    @best_effort
    def track(self, task: asyncio.Task, samples: Any) -> None:
        identities = []
        for sample in _iter_samples(samples):
            # The existing completed-result fast path performs no generation.
            if getattr(getattr(sample, "status", None), "name", None) in ("COMPLETED", "TRUNCATED"):
                continue
            identity = id(sample)
            if identity not in self.members:
                self.members[identity] = sample
                self.pending.add(identity)
            identities.append(identity)
            # A child replaces its group task as owner. A failing gather must
            # not close siblings that are still generating.
            self.owners[identity] = task
        for identity in identities:
            if identity not in self.sample_observations:
                self.sample_observations[identity] = _admit_sample(
                    self.args, self.members[identity], self.observation, evaluation=self.evaluation
                )

        @best_effort
        def done(finished: asyncio.Task) -> None:
            remaining = [i for i in identities if i in self.pending and self.owners.get(i) is finished]
            if remaining:
                error = asyncio.CancelledError() if finished.cancelled() else finished.exception()
                for identity in remaining:
                    # Only a pre-dispatch failure/cancellation/abort reaches
                    # this fallback; successful generation finishes below.
                    self.finish(self.members[identity], [], error)

        task.add_done_callback(done)

    @best_effort
    def finish(self, sample: Any, results: list[Any], error: BaseException | None) -> None:
        identity = id(sample)
        if identity not in self.pending:
            return
        self.end_time = time.time_ns()
        self.pending.remove(identity)
        self.owners.pop(identity, None)
        observation = self.sample_observations.pop(identity, None)
        if observation is not None:
            observation.finish(sample, results, error, end_time=self.end_time)
        self.close_if_finished()

    @best_effort
    def close_if_finished(self) -> None:
        if self.sealed and not self.pending:
            self.members.clear()
            self.owners.clear()


@contextmanager
def generation_batch(args: Any, *, evaluation: bool = False) -> Iterator[None]:
    batch = _GenerationBatch(args, evaluation) if enabled(args) else None
    token = _GENERATION_BATCH.set(batch)
    try:
        yield
    finally:
        if batch is not None:
            batch.sealed = True
            batch.close_if_finished()
        _GENERATION_BATCH.reset(token)


def track_generation_task(task: asyncio.Task, samples: Any) -> asyncio.Task:
    batch = _GENERATION_BATCH.get()
    if batch is not None:
        batch.track(task, samples)
    return task


def seal_generation_batch() -> None:
    batch = _GENERATION_BATCH.get()
    if batch is not None:
        batch.sealed = True
        batch.close_if_finished()


def trace_generation_window(function: Callable) -> Callable:
    @wraps(function)
    async def call(args: Any, *rest: Any, **kwargs: Any) -> Any:
        with generation_batch(args, evaluation=True):
            return await function(args, *rest, **kwargs)

    return call


def trace_generation(function: Callable) -> Callable:
    @wraps(function)
    async def call(state: Any, args: Any, sample: Any, *rest: Any, **kwargs: Any) -> Any:
        if not enabled(args):
            return await function(state, args, sample, *rest, **kwargs)
        batch = _GENERATION_BATCH.get()
        if batch is not None:
            results = []
            error = None
            try:
                detail = batch.sample_observations.get(id(sample))
                with inference_context(detail.span if detail is not None else None):
                    result = await function(state, args, sample, *rest, **kwargs)
                results = list(_iter_samples(result))
                return result
            except BaseException as exc:
                error = exc
                raise
            finally:
                batch.finish(sample, results, error)
        detail = _admit_sample(args, sample, current_stage(), evaluation=kwargs.get("evaluation", False))
        results, error = [], None
        try:
            with inference_context(detail.span if detail is not None else None):
                result = await function(state, args, sample, *rest, **kwargs)
            results = list(_iter_samples(result))
            return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            if detail is not None:
                detail.finish(sample, results, error, end_time=time.time_ns())

    return call
