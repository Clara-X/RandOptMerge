# 低秩噪声 RandOpt v1 计划

## Summary
先实现“可控噪声形状 + 单模型扰动验证”，本轮不把 model merge 作为成功标准。目标是在 countdown + `allenai/Olmo-3-7B-Instruct` 上比较 base、dense Gaussian、low-rank Gaussian，验证 top 扰动单模型是否能超过 base，并把噪声元数据保存好，方便下一轮接 model merge。

## Key Changes
- 新增统一噪声生成模块，例如 `utils/noise_utils.py`：
  - `dense`: 当前各向同性高斯噪声。
  - `low_rank`: 仅对 2D 参数生成 `U @ V / sqrt(rank)`，使单元素方差与 dense 噪声大致可比。
  - v1 实验中 1D 参数、bias、norm 默认不扰动。
  - 支持 `legacy` 和 `paramwise` seed policy；旧结果缺字段时按 legacy 兼容，新实验用 `paramwise`。
- 扩展 `utils/worker_extn.py`：
  - `perturb_self_weights` / `restore_self_weights` 接收噪声 spec。
  - 保持旧调用方式可用。
  - restore 必须用同一 spec 反向生成噪声。
- 扩展 `randopt.py` CLI：
  - `--noise_shapes dense,low_rank`
  - `--noise_ranks 4,8,16`
  - `--noise_seed_policy paramwise`
  - `--noise_target 2d`
  - `--eval_ensemble true/false`，本轮实验命令用 `false`。
  - `--eval_top_single 10`，对验证集 top-N 扰动在 test set 上逐个评估。
- 更新结果格式：
  - `top_k_models` 每项保存 `seed/sigma/noise_shape/rank/noise_target/noise_seed_policy/train_reward/test_accuracy`。
  - `results.json` 增加 `noise_config_stats` 和 `single_model_results`。
  - resume/reproduce 对旧 JSON 缺失字段时默认 dense legacy。

## Experiment Plan
- 默认基准沿用已有配置：countdown + `allenai/Olmo-3-7B-Instruct`。
- 候选生成采用 balanced grid：在 `sigma × noise_shape × rank` 上尽量均匀分配 population，避免某个 rank 被随机采样太少。
- 选择逻辑仍按 train reward 排序；新增单模型 test 评估：
  - `base_train/base_test`
  - dense top-1/top-N test
  - low-rank 各 rank top-1/top-N test
  - best perturb test 是否超过 base test
- 本轮不跑多数投票；保留原 ensemble 流程，默认兼容旧行为。

## Test Plan
- 单元测试：
  - dense legacy 与旧噪声生成保持一致。
  - low-rank 只影响 2D 参数，1D 参数保持不变。
  - 同一 seed/spec 可复现，restore 后权重回到扰动前。
  - low-rank 噪声矩阵 rank 不超过配置 rank。
  - 新旧 `top_k_seeds.json` 都能被 `utils/repro_seed.py` 读取。
- 轻量验证：
  - `python -m unittest` 跑噪声工具测试。
  - `python -m compileall randopt.py utils`
  - GPU smoke run：小 population、小 train/test sample，确认 dense/low_rank 都能完成采样、保存 JSON、评估 top 单模型。

## Assumptions
- v1 只回答“控制噪声形状后，能否扰动出更好的单模型”。
- 低秩噪声第一版只覆盖二维权重矩阵。
- model merge 评估放到下一轮；本轮保存的 spec 足够让 merge 阶段复用同一批低秩扰动。
