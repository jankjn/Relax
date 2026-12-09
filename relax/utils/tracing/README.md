# Relax tracing adaptor 设计约定

本包将 Relax 的业务对象和执行边界适配到 RL Lens，负责属性抽取、结果整理和上下文传递。新增埋点时，业务代码提供执行边界与输入，采集逻辑留在 adaptor 内。

## 职责与接口边界

RL Lens 负责 span 语义、默认属性、生命周期、私有 Provider 和导出器。本包负责 Relax 数据适配及后端差异；接入后端原生埋点时，在对应执行范围内激活父 span，不替换全局 OTel Provider。

业务代码使用本包的公开接口，公共能力从根包导入，领域能力从下表中的模块导入。公开模块选择真实实现或 fallback，具体采集逻辑和状态留在私有模块中。

| 模块                               | 公开能力                                          |
| ---------------------------------- | ------------------------------------------------- |
| [`decorators.py`](./decorators.py) | reward、filter、transfer 装饰器                   |
| [`train.py`](./train.py)           | 训练 rank、模型训练、log probs 与 update 结果采集 |
| [`advantage.py`](./advantage.py)   | 不同后端的 advantage 结果采集                     |
| [`rollout.py`](./rollout.py)       | 普通 rollout 的 sample 调用范围与生成模式记录     |
| [`agentic.py`](./agentic.py)       | Session 持有的 `SessionTrace`                     |
| [`service.py`](./service.py)       | 服务副本初始化装饰器                              |

## 接入示例

局部阶段使用 context manager；函数边界清晰时使用 decorator。

```python
from relax.utils import tracing

with tracing.stages.train_step("actor", step=step) as span:
    refs = model.async_train(step, trace_headers=span.headers())
```

Decorator 接收工厂函数，为每次调用创建独立 span；`step`、`parent_headers` 指定被装饰函数的参数名。

```python
from relax.utils import tracing


@tracing.traced(tracing.stages.rollout_generate, step="rollout_id", parent_headers="trace_headers")
async def generate(self, rollout_id: int, *, trace_headers: dict[str, str] | None = None) -> None:
    ...
```

跨调用的状态由生命周期所有者持有，例如 Session 持有 `SessionTrace`。训练范围内的结果通过 ContextVar 收集，由 `record_samples`、`record_optimizer_result` 等接口更新；退出范围时在 `finally` 中恢复上下文。

## 生命周期与上下文

- `with` 默认在退出时结束 span；手动持有的 span 由其生命周期所有者结束。业务结束后还需整理结果时，先调用 `freeze_end()` 固定结束时间。
- GPU 结果需要延后读取时，使用 `end_on_exit=False`，后台读取完成后写入结果并调用 `end()`；失败和关闭路径也须收尾。采集不能在训练热路径增加 `.item()`、`.tolist()` 或同步等待。
- 跨 Ray、进程或请求边界时，通过 `headers()`／`current_headers()` 传出上下文，通过 `parent_headers` 接入。推理请求使用 `inject_context(headers)` 从当前 Stage 或显式指定的 `parent` 原地注入请求头并返回该字典，省略 `headers` 时新建字典，保留路由信息。
- 常驻任务使用生命周期所有者持有的 Stage 显式生成请求 headers，避免依赖任务创建时继承的上下文。
- 进程角色和固定拓扑在进程初始化时登记；操作输入、结果和动态 step 放在 span 上。run/job 配置由 SDK 初始化并传播。

## 可选依赖与容错

- 仅顶层 `rl_lens` 包不存在时使用 [`fallback.py`](./fallback.py)。SDK 内部依赖缺失或版本不兼容时保留报错；SDK 已安装但未启用采集时仍使用真实 adaptor。
- 新增公开接口须补齐 fallback，保持业务调用、返回值、同步／异步行为和异常传播；无采集时不启动后台任务，也不能根据 span 状态改变业务流程。
- 缺包时仍保留标准 `OTEL_*` 配置传播，供后端原生遥测使用。采集错误在 adaptor 边界处理，业务调用方无需额外包裹 tracing 专用的 `try/except`。
