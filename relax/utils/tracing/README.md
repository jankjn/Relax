# Relax tracing adaptor 设计约定

本包负责把 Relax 的业务对象和执行边界适配到 RL Lens。新增埋点时，目标是让业务代码只表达“在哪里记录”和“提供哪些输入”，把属性抽取、结果整理、上下文管理和容错留在 adaptor 内部。

## 职责与接口边界

- **RL Lens** 负责 span 语义定义、默认属性、隐式上下文、span 生命周期，以及私有 Provider 和导出器。本包不替换全局 OTel Provider；接入后端原生埋点时，只在需要的执行范围内激活其父 span。
- **本包** 负责从 Relax 对象中提取信息、关联样本和训练更新、处理后端差异，以及在实际业务边界记录结果。
- **业务代码** 通过本包的公开接口接入，不直接导入 `rl_lens`，也不导入本包以下划线开头的实现模块。

根包只导出跨阶段使用的能力。领域能力从对应模块导入，各模块的 `__all__` 是公开接口清单，按业务顺序组织并保持最小范围。只在 adaptor 内部使用的 helper、ContextVar、后台读取器和状态对象放在私有模块中。

| 位置                                                                                        | 职责                                                  |
| ------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| [`__init__.py`](./__init__.py)                                                              | 检测 SDK 是否存在，选择通用接口的真实实现或 fallback  |
| [`_runtime.py`](./_runtime.py)                                                              | SDK 接入、运行初始化、通用上下文与推理 headers 适配   |
| [`decorators.py`](./decorators.py)                                                          | reward、filter、transfer 的公开装饰器                 |
| [`train.py`](./train.py)                                                                    | 训练 rank、模型训练、log probs 和 update 结果采集入口 |
| [`advantage.py`](./advantage.py)                                                            | Megatron、CPU 服务和 custom advantage 的结果采集入口  |
| [`rollout.py`](./rollout.py)                                                                | 普通 rollout 的任务和 sample 生命周期入口             |
| [`agentic.py`](./agentic.py)                                                                | Session 持有的 `SessionTrace`                         |
| [`service.py`](./service.py)                                                                | 服务生命周期、部署上下文和副本初始化入口              |
| `_decorators.py`、`_train.py`、`_advantage.py`、`_rollout.py`、`_agentic.py`、`_service.py` | 对应领域的真实采集实现                                |
| [`_sample_data.py`](./_sample_data.py)                                                      | 内部样本标识和遍历                                    |
| [`fallback.py`](./fallback.py)                                                              | 缺少 RL Lens 时的全部空实现                           |

公开领域模块只选择实现，不承载采集逻辑。真实实现依赖 `_runtime.py` 和必要的内部 helper，避免通过公开模块绕回自身或形成循环依赖。

## 如何选择接入方式

### 只记录执行范围

局部业务阶段使用 context manager；函数边界清晰、参数提取简单时使用 decorator。通常只需要增加一个 `with` 或一个 decorator。

```python
from relax.utils.tracing import stages

with stages.train_step("actor", step=step) as span:
    refs = model.async_train(step, trace_headers=span.headers())
```

`RLTracer` 工厂在调用时就创建 span，`with` 负责激活上下文和退出收尾。因此 decorator 传入工厂函数，保证每次调用创建自己的 span：

```python
from relax.utils.tracing import stages, traced


@traced(stages.rollout_generate, step="rollout_id", parent_headers="trace_headers")
async def generate(self, rollout_id: int, *, trace_headers: dict[str, str] | None = None) -> None:
    ...
```

decorator 中的 `step`、`parent_headers` 是被装饰函数的参数名。针对已有函数的领域装饰器也通过 `sample_arg`、`step_arg`、`prefix_arg` 等参数指定提取位置；保持原函数的业务签名、返回值和异常行为。为 reloadable function 包装埋点时，在加载后包装，并注明对应的 reloadable function 和配置项。

### 需要持续收集结果

复杂的数据抽取留在领域 adaptor，不堆进通用 decorator。按状态的实际所有者选择两种方式：

- **显式生命周期对象**：Session 等业务对象持有 trace 对象，在 start、配置确定、执行结束和 finish 等边界调用对应方法。调用方显式提供对象和结果，trace 对象负责转换为 span 数据。
- **执行范围内的隐式收集**：模型训练期间，通过 ContextVar 维护当前结果和当前 update；`record_samples`、`record_optimizer_result` 更新该范围的数据，窗口退出后汇总写入 span。

ContextVar 声明靠近所属功能；设置和恢复放在同一执行范围内，并在 `finally` 中恢复。没有对应采集范围时，`record_*` 应直接忽略调用。新采集需求先复用这些边界，不默认增加通用 collector 层。

`rl.sample.generate.type` 区分 `sglang` 和 `agentic` 两种 sample span。普通 SGLang rollout 的 `rl.rollout.sample` 覆盖一次 `generate_and_rm()` 调用，返回、报错或中断时都结束。`rl.sample.index`、`rl.group.index` 记录实际样本和分组下标；缓存回流创建新的 span，通过相同样本下标关联；`rl.step.id` 表示本次处理轮次。单样本 reward 和 OPD prefill 包含在该范围内，group reward 位于范围外。Agentic 的 Session 生命周期保持独立。

`record_sample_mode()` 在实际分支通过 `rl.sample.generation.mode` 记录 `generate`（首次生成）、`resume_generate`（policy 续跑）、`resume_reward`（仅恢复 reward）或 `reuse`（复用已完成结果）；未到达这些分支时省略模式。`rl.sample.generation.start_step` 记录首次调用 policy generator 的轮次，包括被中断的尝试。对应内部 metadata 随 Sample 保留，缓存和仅恢复 reward 时不更新；历史未知时省略。partition 分配、surplus 和回 buffer 的决定由外层 rollout 调度负责。

## span 生命周期与结果写入

- 普通同步范围由 `with stages.xxx(...)` 结束 span；手动持有的 span 由其生命周期所有者结束。
- 业务操作结束后，如果还需要整理采集数据，先调用 `freeze_end()` 固定业务结束时间，再写入结果，最后结束 span，避免把整理开销算入业务耗时。
- GPU 结果需要延后读取时，使用 `end_on_exit=False`。`with` 退出后恢复当前上下文，后台读取完成后写入结果并调用 `end()`；计算失败路径也必须结束 span。
- GPU 读取和等待留在专用的结果适配函数与后台读取器中，不在训练热路径为了采集调用 `.item()`、`.tolist()` 或同步等待。
- 后台读取提交失败、读取失败和资源关闭时，也要覆盖 span 的收尾，不能只处理成功路径。

当前 Megatron advantage 的实现见 [`_advantage.py`](./_advantage.py)，模型训练的范围内汇总见 [`_train.py`](./_train.py)。不要为了统一耗时记录，把不同的数据布局和设备读取过程混成一套隐式协议。

## 上下文与属性传递

span 的父子关系表达实际调用层级。跨 Ray、进程或请求边界时，发送端从 span 的 `headers()` 或 `current_headers()` 获取 carrier，接收端通过 `parent_headers` 接入。推理 HTTP 请求通过 `inference_headers()` 合并已有请求头，保留路由等业务 headers。

常驻任务不能依赖后续调用自动更新其上下文。需要关联某次请求或 step 时，在实际执行范围内显式建立上下文。span 已退出当前范围但尚未结束时，也不要把它当作自动生效的父级。

调用 SDK 阶段接口时，轮次参数使用 `step`；保留原业务函数的参数名，通过 decorator 显式映射。能由 SDK 默认继承的属性不重复传递；需要跨边界的信息由拥有该信息的业务位置显式提供，不能通过猜测调用栈补齐。

进程角色、后端名称和固定并行拓扑在进程初始化时登记为 process attributes。具体操作的输入、结果和动态 step 放在对应 span 上。run/job 等 Resource 信息由 SDK 初始化与传播，不在每个 span 的 adaptor 中重复生成。

## 缺包降级与容错

根包统一检查 RL Lens 是否可导入。仅顶层 `rl_lens` 包不存在时选择 fallback；SDK 内部依赖缺失、版本不兼容等安装问题保留报错。SDK 存在但采集未开启时，仍使用真实 adaptor，由既有 enabled 判断和 SDK 的 inactive span 处理。

缺包时，各公开模块只加载 [`fallback.py`](./fallback.py)，不加载真实采集实现。新增公开接口时，需要同时补齐对应的降级行为：

| 接口类型                                  | fallback 约定                                                                                                |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| 开关与记录函数                            | `enabled()` 返回 `False`；记录函数不采集、不启动后台任务                                                     |
| decorator                                 | 返回原函数，保留同步／异步调用和异常行为                                                                     |
| 空 context manager                        | 正常执行内部业务，不吞异常                                                                                   |
| `stage()`、`stages.xxx()`、服务 operation | 返回可调用的空 span 对象；不能返回 `None`                                                                    |
| 空 span                                   | `span` 为 `None`；写入和结束为空操作；headers 与继承属性为空字典，context 为 `None`，`freeze_end()` 返回整数 |
| 配置和 task 转换                          | 返回原 config／task，保持位置参数和关键字参数调用兼容                                                        |
| 推理 headers                              | 原样返回已有 headers，不删除业务请求头                                                                       |
| `SessionTrace`                            | 生命周期方法为空操作；`headers()` 返回空字典，`failure` 始终为 `None`，不保存失败信息                        |
| worker 环境                               | 保留标准 `OTEL_*` 配置传播，供其他原生遥测使用                                                               |

采集失败应在 adaptor 的数据采集边界处理，不要求业务调用方额外包裹 tracing 专用的 `try/except`。保持业务函数的调用次数、返回值和异常传播；空 span 或 span 采集状态不能决定训练、过滤、奖励和资源清理等业务行为。
