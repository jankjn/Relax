# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Internal sample identities, traversal and source metadata."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

from relax.utils.agentic_obs.writers import best_effort


def _export_id(sample: Any) -> str:
    value = getattr(sample, "sample_export_id", -1)
    if value is not None and value >= 0:
        return str(value)
    # Custom generators may export multiple rows with the same sample.index.
    if not isinstance(sample.metadata, dict):
        sample.metadata = {}
    return sample.metadata.setdefault("_rl_export_id", uuid.uuid4().hex)


def _iter_samples(value: Any) -> Iterator[Any]:
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_samples(item)
    else:
        yield value


@best_effort
def _publish_source(samples: list[Any], observation: Any) -> None:
    carrier = observation.context()
    if carrier is not None:
        for sample in samples:
            if not isinstance(sample.metadata, dict):
                sample.metadata = {}
            sample.metadata["_rl_source"] = carrier
