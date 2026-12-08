# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Public service tracing adapters, optional when RL Lens is unavailable."""

from . import _SDK_AVAILABLE


if _SDK_AVAILABLE:
    from ._service import (
        current,
        deployment_config,
        operation,
        phase_task,
        restart_requested,
        trace_replica_init,
    )
else:
    from . import fallback as _fallback

    current = restart_requested = _fallback._noop
    operation = _fallback._span
    phase_task = _fallback.phase_task
    deployment_config = _fallback.deployment_config
    trace_replica_init = _fallback._identity


__all__ = [
    "current",
    "operation",
    "restart_requested",
    "phase_task",
    "deployment_config",
    "trace_replica_init",
]
