# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Public Relax tracing interfaces backed by the private RL Lens provider."""

from importlib import import_module as _import_module


try:
    _import_module("rl_lens")
except ModuleNotFoundError as error:
    if error.name != "rl_lens":
        raise
    _SDK_AVAILABLE = False
else:
    _SDK_AVAILABLE = True


if _SDK_AVAILABLE:
    from ._runtime import (
        current_headers,
        enabled,
        flush,
        get_runtime_envs,
        inference_headers,
        initialize_run,
        iteration_context,
        process_group,
        process_role,
        record_job_setup,
        run_id,
        set_process_attribute,
        set_process_role,
        stage,
        stages,
        trace_iteration,
        traced,
    )
else:
    from .fallback import (
        current_headers,
        enabled,
        flush,
        get_runtime_envs,
        inference_headers,
        initialize_run,
        iteration_context,
        process_group,
        process_role,
        record_job_setup,
        run_id,
        set_process_attribute,
        set_process_role,
        stage,
        stages,
        trace_iteration,
        traced,
    )


__all__ = [
    # Run initialization and worker configuration.
    "enabled",
    "initialize_run",
    "run_id",
    "get_runtime_envs",
    "record_job_setup",
    # Span creation through context managers and decorators.
    "stage",
    "stages",
    "traced",
    # Step context and propagation across RPC and inference requests.
    "iteration_context",
    "trace_iteration",
    "current_headers",
    "inference_headers",
    # Process identity and shared span attributes.
    "set_process_role",
    "process_role",
    "process_group",
    "set_process_attribute",
    # Export completed spans before shutdown.
    "flush",
]
