# v0.2.0 至当前工作区审核记录

范围：git diff v0.2.0 -w，共 98 个已跟踪文件，包含未提交修改。日期：2026-12-08。
每批 .diff 为冻结快照；manifest.json 保存 SHA-256。用户通过只适用于对应内容，后续改动须重新审核。

| 批次 | 内容                       | 文件数 | 用户状态       |
| ---- | -------------------------- | -----: | -------------- |
| 01   | 依赖与配置                 |      2 | 已通过         |
| 02   | 运行时与无 SDK 降级        |      5 | 已更新，待审核 |
| 03   | 装饰器与服务边界及共享测试 |      5 | 待审核         |
| 04   | Rollout 与样本追踪         |      6 | 待审核         |
| 05   | Agentic 生命周期与导出     |     14 | 待审核         |
| 06   | Advantage 与数据来源       |     10 | 待审核         |
| 07   | 训练与权重同步             |     23 | 待审核         |
| 08   | Megatron 遥测与镜像补丁    |      6 | 待审核         |
| 09   | SGLang 遥测与请求传播      |      3 | 待审核         |
| 10   | 启动及跨进程环境传播       |      9 | 待审核         |
| 11   | 示例 Agent 与回归          |      2 | 待审核         |
| 12   | 验证及采集工具             |      3 | 待审核         |
| 13   | 训练实验脚本               |      6 | 待审核         |
| 14   | 文档及语义约定             |      4 | 待审核         |

## 覆盖说明

共享测试 test_rl_tracing.py 归档于 03，其功能用例须随相关批次交叉审核。
未跟踪文件不属于上述 diff，另列待核定：docker/patch/megatron/20261207-9e68a11.patch、tests/cpu/backends/megatron/test_distributed_optimizer_param_group_mapping.py、notes/、.redInfo、.worktrees/。审核记录自身不属于产品改动。

## 用户通过记录

2026-12-08：用户明确通过第 01 条及其关联 initialize_run 开关映射与回归测试，授权本地提交。第 02 批其余运行时内容仍待审核。

## 第 01 批反馈与修改

已按反馈修改，用户于 2026-12-08 确认通过。

- requirements.txt 移除 rl-lens 强制依赖，相对 v0.2.0 此文件已无改动；可选安装继续复用已有无 SDK 降级路径。
- env.py 仅保留 RELAX_OTEL_ENABLED，默认 False；移除 RELAX_OTEL_DIR / RELAX_OTEL_RUN_ID。
- initialize_run 在 SDK 初始化前读取 Relax 开关，为真则设置 RL_LENS_ENABLED=true；未启用时保留 SDK 自身配置。
- 初始化实现和回归测试归属第 02 批，两个批次的快照及哈希已更新；初稿保存在 \*.initial.diff。

验证：21 passed（test_rl_lens_integration.py + test_tracing_fallback.py），使用本地 rl-lens/src；pytest 提示环境未识别 asyncio_mode。未运行多节点 GPU 集成：本次修改为 CPU 环境配置逻辑。
新增用例扩展已有集成测试，覆盖真实初始化与配置传播；原测试未覆盖 Relax 到 SDK 开关映射，新增 4 个轻量 CPU 用例。
git diff --check 被既有 Megatron patch 的两处尾空白阻止，本次所改文件的检查单独执行。
