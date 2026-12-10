# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Relax's environment bridge to the process-local rl-lens SDK."""

import asyncio
import json
import os
import re
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
from rl_lens import RLTracer, TraceConfig
from rl_lens import tracing as sdk_tracing

from relax.utils.tracing import _runtime as tracing
from relax.utils.tracing import get_runtime_envs
from relax.utils.types import Sample


@pytest.fixture(autouse=True)
def process_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("RUN_NAME", raising=False)
    monkeypatch.delenv("RELAX_TRACING_ENABLED", raising=False)
    monkeypatch.delenv("RELAX_TRACING_ENDPOINT", raising=False)
    monkeypatch.delenv("RELAX_TRACING_BACKENDS", raising=False)
    for name in list(os.environ):
        if name.startswith(("RL_LENS_", "OTEL_", "MEGATRON_OTEL_", "NEMO_LENS_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tracing.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(sdk_tracing, "_TRACER_PID", None)
    monkeypatch.setattr(sdk_tracing, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(sdk_tracing, "_TRACER", None)
    monkeypatch.setattr(sdk_tracing, "_TRACER_INITIALIZATION_FAILED", False)
    monkeypatch.setattr(sdk_tracing, "_PROCESS_ATTRIBUTES", None)
    yield
    if sdk_tracing._TRACER_PROVIDER is not None:
        sdk_tracing._TRACER_PROVIDER.shutdown()


def attribute_values(record):
    result = {}
    for entry in record.get("attributes", []):
        value = entry["value"]
        result[entry["key"]] = int(value["intValue"]) if "intValue" in value else next(iter(value.values()))
    return result


def read_spans(root):
    tracing.flush()
    return [
        {**span, "resource": attribute_values(resource["resource"]), "attributes": attribute_values(span)}
        for path in root.glob("*.jsonl")
        for line in path.read_text().splitlines()
        for resource in json.loads(line)["resourceSpans"]
        for scope in resource["scopeSpans"]
        for span in scope["spans"]
    ]


def test_initialize_run_sets_configuration_without_initializing_provider(tmp_path):
    args = Namespace()
    tracing.initialize_run(args)
    config = TraceConfig.from_env()
    assert config.run_id == tracing.run_id()
    assert not hasattr(args, "rl_trace_run_id")
    assert re.fullmatch(r"run_\d{8}_\d{6}_[0-9a-f]{12}", config.run_id)
    assert not config.enabled
    assert config.exporter == "otlp"
    assert get_runtime_envs()["RL_LENS_RUN_ID"] == config.run_id
    assert not (tmp_path / "rl-lens-traces").exists()
    previous = config.run_id
    tracing.initialize_run(args)
    assert TraceConfig.from_env().run_id != previous


@pytest.mark.parametrize(
    ("relax_enabled", "sdk_enabled", "expected"),
    [("true", "false", True), ("false", "true", True), ("false", "false", False), (None, None, False)],
)
def test_initialize_run_bridges_relax_enabled(monkeypatch, relax_enabled, sdk_enabled, expected):
    if relax_enabled is not None:
        monkeypatch.setenv("RELAX_TRACING_ENABLED", relax_enabled)
    if sdk_enabled is not None:
        monkeypatch.setenv("RL_LENS_ENABLED", sdk_enabled)

    tracing.initialize_run(Namespace())

    assert tracing.enabled() is expected
    assert os.environ["RL_LENS_ENABLED"] == str(expected).lower()
    assert get_runtime_envs()["RL_LENS_ENABLED"] == str(expected).lower()
    assert sdk_tracing._TRACER_PROVIDER is None


def test_initialize_run_prefers_run_name(monkeypatch):
    monkeypatch.setenv("RUN_NAME", "training-qwen-001")
    monkeypatch.setenv("RL_LENS_RUN_ID", "previous-run")
    args = Namespace()
    tracing.initialize_run(args)
    assert not hasattr(args, "rl_trace_run_id")
    assert os.environ["RL_LENS_RUN_ID"] == "training-qwen-001"
    assert get_runtime_envs()["RL_LENS_RUN_ID"] == "training-qwen-001"


@pytest.mark.parametrize("relax_endpoint", [None, "http://collector:4318/v1/traces"])
def test_initialize_run_configures_all_tracing_backends(monkeypatch, relax_endpoint):
    monkeypatch.setenv("RELAX_TRACING_ENABLED", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://fallback:4318/v1/traces")
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")
    monkeypatch.setenv("MEGATRON_OTEL_ENABLED", "0")
    if relax_endpoint:
        monkeypatch.setenv("RELAX_TRACING_ENDPOINT", relax_endpoint)
    args = Namespace(sglang_enable_trace=None)

    tracing.initialize_run(args)

    env = get_runtime_envs()
    endpoint = relax_endpoint or "http://fallback:4318/v1/traces"
    assert env["RL_LENS_ENABLED"] == "true"
    assert env["RL_LENS_EXPORTER"] == "otlp"
    assert env["OTEL_EXPORTER_OTLP_TRACES_PROTOCOL"] == "http/protobuf"
    assert env["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] == endpoint
    assert args.sglang_enable_trace is True
    assert args.sglang_otlp_traces_endpoint == endpoint
    assert args.custom_megatron_init_path == "relax.backends.megatron.telemetry.initialize"
    assert {key: value for key, value in env.items() if key.startswith("NEMO_LENS_")} == {
        "NEMO_LENS_ENABLED": "1",
        "NEMO_LENS_EXPORTER": "otlp",
        "NEMO_LENS_SPAN_GROUPS": "per_step,microbatch",
        "NEMO_LENS_EXPORT_STRATEGY": "all_ranks",
        "NEMO_LENS_METRICS_ENABLED": "0",
        "NEMO_LENS_LOGS_ENABLED": "0",
        "NEMO_LENS_RUN_ID": env["RL_LENS_RUN_ID"],
    }
    assert "MEGATRON_OTEL_ENABLED" not in env
    assert sdk_tracing._TRACER_PROVIDER is None


def test_initialize_run_backend_selection_overrides_disabled_switches(monkeypatch):
    monkeypatch.setenv("RELAX_TRACING_ENABLED", "true")
    monkeypatch.setenv("RELAX_TRACING_ENDPOINT", "http://collector:4318/v1/traces")
    monkeypatch.setenv("NEMO_LENS_ENABLED", "0")
    args = Namespace(
        sglang_enable_trace=False,
        sglang_otlp_traces_endpoint="original",
        custom_megatron_init_path="custom.initialize",
    )

    tracing.initialize_run(args)

    assert tracing.enabled()
    assert args.sglang_enable_trace is True
    assert args.sglang_otlp_traces_endpoint == "http://collector:4318/v1/traces"
    assert args.custom_megatron_init_path == "relax.backends.megatron.telemetry.initialize"
    assert get_runtime_envs()["NEMO_LENS_ENABLED"] == "1"
    assert get_runtime_envs()["NEMO_LENS_EXPORTER"] == "otlp"


@pytest.mark.parametrize(
    ("backends", "configure_sglang", "configure_megatron"),
    [("sglang", True, False), (" megatron ", False, True), ("", True, True)],
)
def test_initialize_run_only_configures_selected_backends(monkeypatch, backends, configure_sglang, configure_megatron):
    monkeypatch.setenv("RELAX_TRACING_ENABLED", "true")
    monkeypatch.setenv("RELAX_TRACING_BACKENDS", backends)
    monkeypatch.setenv("NEMO_LENS_ENABLED", "1")
    monkeypatch.setenv("RELAX_TRACING_ENDPOINT", "http://collector:4318/v1/traces")
    args = Namespace(sglang_enable_trace=True, sglang_otlp_traces_endpoint="original")

    tracing.initialize_run(args)

    assert tracing.enabled()
    assert args.sglang_enable_trace is True
    assert args.sglang_otlp_traces_endpoint == ("http://collector:4318/v1/traces" if configure_sglang else "original")
    assert get_runtime_envs()["NEMO_LENS_ENABLED"] == "1"
    assert ("NEMO_LENS_EXPORTER" in get_runtime_envs()) is configure_megatron
    assert hasattr(args, "custom_megatron_init_path") is configure_megatron


@pytest.mark.parametrize("active", [False, True])
def test_record_job_setup_uses_current_args(monkeypatch, tmp_path, active):
    monkeypatch.setenv("RL_LENS_ENABLED", str(active).lower())
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")
    parameters = {
        "dynamic_sampling_filter_path": "custom.filter",
        "partial_rollout": True,
        "hybrid": True,
        "fully_async": False,
        "colocate": False,
        "agentic_prelaunch": False,
        "rollout_batch_size": 64,
        "over_sampling_batch_size": 64,
        "n_samples_per_prompt": 8,
        "num_rollout": 10,
    }
    args = Namespace(**parameters, hf_checkpoint="not-selected")
    tracing.initialize_run(args)
    assert sdk_tracing._TRACER_PROVIDER is None
    args.num_rollout = parameters["num_rollout"] = 20
    tracing.record_job_setup(args)
    records = read_spans(tmp_path / "rl-lens-traces" / tracing.run_id())
    if not active:
        assert records == []
        assert sdk_tracing._TRACER_PROVIDER is None
        return
    (record,) = records
    assert record["name"] == "relax.job.setup"
    assert not record.get("parentSpanId")
    assert {key: value for key, value in record["attributes"].items() if key.startswith("args.")} == {
        f"args.{key}": value for key, value in parameters.items()
    }


def test_initialize_run_preserves_exporter_and_normalizes_enabled(monkeypatch, tmp_path):
    monkeypatch.setenv("RL_LENS_ENABLED", "1")
    monkeypatch.setenv("RL_LENS_EXPORTER", "both")
    monkeypatch.setenv("OTEL_EXPORTER_FILE_DIR", str(tmp_path / "custom-traces"))
    args = Namespace(use_agentic_rollout=True)
    tracing.initialize_run(args)
    assert tracing.enabled()
    assert os.environ["RL_LENS_ENABLED"] == "true"
    assert os.environ["RL_LENS_EXPORTER"] == "both"
    assert args.agentic_obs_run_id == tracing.run_id()
    assert args.rl_trace_dir == str(tmp_path / "custom-traces")
    assert args.dump_agentic_obs == str(Path(args.rl_trace_dir) / "agentic")


def test_runtime_env_forwards_resource_and_exporter_settings(monkeypatch):
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "team=rl,cluster=local")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://localhost:4318/v1/traces")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x-test=local")
    monkeypatch.setenv("OTEL_BSP_SCHEDULE_DELAY", "500")
    monkeypatch.setenv("UNRELATED_VALUE", "private")
    tracing.initialize_run(Namespace())
    environment = get_runtime_envs()
    assert environment["OTEL_RESOURCE_ATTRIBUTES"] == "team=rl,cluster=local"
    assert environment["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] == "http://localhost:4318/v1/traces"
    assert environment["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] == "x-test=local"
    assert environment["OTEL_BSP_SCHEDULE_DELAY"] == "500"
    assert "UNRELATED_VALUE" not in environment


def test_worker_uses_propagated_configuration_and_parent(monkeypatch, tmp_path):
    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "team=rl")
    args = Namespace()
    tracing.initialize_run(args)
    with tracing.stages.rollout_generate(step=3) as parent:
        assert parent.span is not None
        headers = parent.headers()
    repo = Path(__file__).resolve().parents[4]
    environment = {key: value for key, value in os.environ.items() if not key.startswith(("RL_LENS_", "OTEL_"))}
    environment.update(get_runtime_envs())
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import json, sys
from argparse import Namespace
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
from rl_lens import RLTracer, set_process_attribute
set_process_attribute("rl.parallel.global.rank", 0)
set_process_attribute("rl.parallel.global.world_size", 1)
with RLTracer().train_rank("actor", parent_headers=json.loads(sys.argv[3])) as span:
    assert span.span is not None
""",
            str(repo),
            str(Path(sdk_tracing.__file__).resolve().parents[1]),
            json.dumps(headers),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    output = tmp_path / "rl-lens-traces" / tracing.run_id()
    records = read_spans(output)
    assert len(list(output.glob("*.jsonl"))) == 2
    assert len({record["resource"]["process.pid"] for record in records}) == 2
    assert {record["resource"]["rl.run.id"] for record in records} == {tracing.run_id()}
    assert all(record["resource"]["team"] == "rl" for record in records)
    root = next(record for record in records if record["name"] == "rl.rollout.generate")
    worker = next(record for record in records if record["name"] == "rl.actor.train_rank")
    assert worker["parentSpanId"] == root["spanId"]
    assert worker["traceId"] == root["traceId"]


@pytest.mark.parametrize("enabled,sdk_disabled", [("false", "false"), ("true", "true")])
def test_disabled_stage_preserves_business_exception(monkeypatch, enabled, sdk_disabled):
    monkeypatch.setenv("RL_LENS_ENABLED", enabled)
    monkeypatch.setenv("OTEL_SDK_DISABLED", sdk_disabled)
    args = Namespace()
    tracing.initialize_run(args)
    failure = RuntimeError("business failure")
    assert not tracing.enabled()
    with pytest.raises(RuntimeError) as raised, tracing.stage("disabled") as span:
        assert span.span is None
        raise failure
    assert raised.value is failure


def test_sample_reward_hooks_preserve_identity(monkeypatch, tmp_path):
    from relax.utils.tracing import decorators as decorators
    from relax.utils.tracing import rollout as hooks

    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")
    args = Namespace(hf_checkpoint="models/policy", rm_type="math", custom_rm_path=None, reward_key=None)
    tracing.initialize_run(args)
    value = Sample(index=7)

    @hooks.trace_rollout_sample(args_arg="args", sample_arg="sample")
    async def generate(state, args, sample):
        return sample

    @decorators.trace_reward(args_arg="args", sample_arg="sample")
    async def reward(args, sample):
        return 0.0

    async def execute():
        with tracing.iteration_context(0):
            assert await generate(None, args, value) is value
            assert await reward(args, value) == 0.0

    asyncio.run(execute())
    root = tmp_path / "rl-lens-traces" / tracing.run_id()
    records = read_spans(root)
    sample = next(record for record in records if record["name"] == "rl.rollout.sample")
    score = next(record for record in records if record["name"] == "rl.reward.score")
    assert not score.get("links")
    assert all(record["name"] != "rl.reward.batch" for record in records)
    assert sample["attributes"]["rl.sample.index"] == value.index
    assert "_rl_sample_id" not in value.metadata
    assert "_rl_source" not in value.metadata
    assert sample["attributes"]["rl.model.name"] == "policy"
    assert sample["attributes"]["rl.step.id"] == 0
    assert "rl.reward.name" not in score["attributes"]
    assert "rl.reward.type" not in score["attributes"]


def test_filter_hook_retains_business_result_and_inline_members(monkeypatch, tmp_path):
    from relax.engine.filters.base_types import DynamicFilterOutput, call_dynamic_filter
    from relax.utils.tracing.decorators import trace_filter_function

    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")
    args = Namespace(dynamic_sampling_filter_path="custom.filter")
    tracing.initialize_run(args)
    result = DynamicFilterOutput(keep=False, reason="constant group reward")
    values = [SimpleNamespace(metadata={}, sample_export_id=-1) for _ in range(2)]

    @trace_filter_function
    def filter_function(args, samples):
        return result

    assert call_dynamic_filter(filter_function, args, values) is result
    root = tmp_path / "rl-lens-traces" / tracing.run_id()
    records = read_spans(root)
    assert len(records) == 1
    span = next(record for record in records if record["name"] == "rl.data.filter")
    members = json.loads(span["attributes"]["rl.filter.results"])
    assert len(members) == 2
    assert all(member["decision"] == "drop" for member in members)


@pytest.mark.parametrize("role", ["actor", "critic"])
def test_training_rpc_preserves_role_and_propagates_parent(monkeypatch, tmp_path, role):
    from relax.utils.tracing import train as rl_train_trace

    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")
    args = Namespace()
    tracing.initialize_run(args)
    owner = SimpleNamespace(args=args, role=role)
    result = object()

    @rl_train_trace.trace_train_rank
    def train(owner, rollout_id):
        rank = tracing.current_stage()
        assert rank.span.attributes["rl.parallel.global.rank"] == 1
        assert rank.span.attributes["rl.parallel.global.world_size"] == 2
        assert rank.span.attributes["rl.step.id"] == rollout_id
        assert rank.span.attributes["rl.timing.scope"] == "operation"
        return result

    with RLTracer().train_step(role, step=3) as parent:
        tracing.set_process_attribute("rl.parallel.global.rank", 1)
        tracing.set_process_attribute("rl.parallel.global.world_size", 2)
        assert train(owner, 3, trace_headers=parent.headers()) is result
    assert tracing.current_stage() is None
    root = tmp_path / "rl-lens-traces" / tracing.run_id()
    records = read_spans(root)
    dispatch = next(record for record in records if record["name"] == f"rl.{role}.train_step")
    rank = next(record for record in records if record["name"] == f"rl.{role}.train_rank")
    assert "rl.parallel.global.world_size" not in dispatch["attributes"]
    assert rank["parentSpanId"] == dispatch["spanId"]
    assert rank["traceId"] == dispatch["traceId"]


def test_sample_calls_use_their_numeric_step_and_parent(monkeypatch, tmp_path):
    from relax.utils.tracing.rollout import trace_rollout_sample

    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")
    args = Namespace()
    tracing.initialize_run(args)
    value = Sample(index=0, status=Sample.Status.ABORTED, sample_export_id=0)

    @trace_rollout_sample(args_arg="args", sample_arg="value")
    async def process(args, value):
        return value

    parents = []
    for step in (0, 1):
        with tracing.iteration_context(step), RLTracer().rollout_generate(step=step) as parent:
            parents.append(f"{parent.span.get_span_context().span_id:016x}")
            assert asyncio.run(process(args, value)) is value
    samples = [
        row for row in read_spans(tmp_path / "rl-lens-traces" / tracing.run_id()) if row["name"] == "rl.rollout.sample"
    ]
    assert len(samples) == 2
    assert [row["attributes"]["rl.step.id"] for row in samples] == [0, 1]
    assert [row["parentSpanId"] for row in samples] == parents
    assert {row["attributes"]["rl.sample.index"] for row in samples} == {0}
    assert "_rl_sample_id" not in value.metadata
    assert all("rl.sample.memberships" not in row["attributes"] for row in samples)
