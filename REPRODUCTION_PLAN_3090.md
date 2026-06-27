# SDPO 8卡3090复现计划

> 本文档基于实际硬件资源（8×RTX 3090 24GB）制定SDPO项目的完整复现计划。

---

## 目录

1. [资源评估与约束分析](#1-资源评估与约束分析)
2. [环境配置](#2-环境配置)
3. [分阶段复现计划](#3-分阶段复现计划)
4. [关键参数调整](#4-关键参数调整)
5. [预期问题与解决方案](#5-预期问题与解决方案)
6. [验证指标与检查点](#6-验证指标与检查点)

---

## 1. 资源评估与约束分析

### 1.1 硬件资源清单

| 资源 | 规格 | 约束 |
|------|------|------|
| **GPU** | 8× RTX 3090 | 每卡 24GB 显存 |
| **系统内存** | 251GB | 充足 |
| **存储** | 需要检查 | 模型+数据+检查点 |
| **CUDA** | 需要 12.x | 与 PyTorch 兼容 |

### 1.2 显存需求估算

```
模型显存需求（7B参数，BF16）：
- 模型参数: 7B × 2 bytes = 14 GB
- 优化器状态 (Adam): 14 GB × 2 = 28 GB
- 梯度: 14 GB
- 激活值: 取决于序列长度和batch size
- vLLM KV Cache: 取决于配置

总计: 约 56 GB + 激活值 + KV Cache

3090 限制: 24 GB / 卡

结论: 需要使用 FSDP 分片，或使用更小的模型
```

### 1.3 关键约束

```
1. 显存限制:
   - 单卡 24GB 无法容纳 7B 模型 + 优化器
   - 必须使用 FSDP (Fully Sharded Data Parallel)
   - 需要 gradient checkpointing 减少激活值内存

2. 序列长度限制:
   - SDPO 需要处理 prompt + feedback + response
   - 原始配置: max_model_len = 18944
   - 3090 限制: 需要缩短到 4096-8192

3. Batch Size 限制:
   - 原始配置: train_batch_size = 32, rollout_n = 8
   - 3090 限制: 需要减小到 4-8

4. 计算速度:
   - 3090 的 BF16 算力不如 A100
   - 训练时间会显著增加
```

### 1.4 可行的模型选择

| 模型 | 参数量 | 显存需求 | 可行性 |
|------|--------|----------|--------|
| Qwen3-8B | 8B | ~16GB (BF16) | 需要 FSDP |
| Qwen2.5-3B | 3B | ~6GB (BF16) | ✅ 推荐 |
| Qwen2.5-1.5B | 1.5B | ~3GB (BF16) | ✅ 快速验证 |
| OLMo-3-7B | 7B | ~14GB (BF16) | 需要 FSDP |

**推荐策略**: 
- 验证阶段: 使用 1.5B-3B 模型快速验证
- 完整复现: 使用 7B-8B 模型 + FSDP

---

## 2. 环境配置

### 2.1 创建虚拟环境

```bash
# 创建 conda 环境
conda create -n sdpo python=3.12 -y
conda activate sdpo

# 安装 PyTorch (CUDA 12.1 兼容 3090)
pip install torch==2.5.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安装依赖
cd /home/chenyizhou/SDPO
pip install -r requirements.txt

# 安装 SDPO
pip install -e .

# 安装 Flash Attention (3090 支持)
pip install flash-attn --no-build-isolation

# 验证安装
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### 2.2 环境变量配置

```bash
# ~/.bashrc 或 session 中添加
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NCCL_P2P_DISABLE=0  # 启用 P2P 通信
export NCCL_IB_DISABLE=1   # 如果没有 InfiniBand
export TOKENIZERS_PARALLELISM=false

# 设置项目路径
export PROJECT_ROOT=/home/chenyizhou/SDPO
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH
```

### 2.3 数据准备

```bash
# 检查数据集
ls -la /home/chenyizhou/SDPO/datasets/

# 如果数据不存在，下载并预处理
cd /home/chenyizhou/SDPO

# 预处理数据 (转换为 parquet 格式)
python data/preprocess.py --data_source datasets/tooluse
python data/preprocess.py --data_source datasets/sciknoweval/chemistry
```

---

## 3. 分阶段复现计划

### 阶段 1: 环境验证与小规模测试 (1-2天)

**目标**: 验证环境配置，确保代码能正常运行

**步骤**:

```bash
# 1.1 运行最简单的测试
cd /home/chenyizhou/SDPO

# 使用最小配置测试
python -m verl.trainer.main_ppo \
    --config-name=ppo_trainer \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B \
    data.train_batch_size=2 \
    actor_rollout_ref.rollout.n=2 \
    data.max_prompt_length=128 \
    data.max_response_length=128 \
    trainer.total_epochs=1 \
    trainer.n_gpus_per_node=8

# 1.2 验证 GRPO baseline
bash run_local_grpo.sh

# 1.3 检查 wandb 日志
# 确认训练曲线正常
```

**检查点**:
- [ ] CUDA 环境正常
- [ ] 依赖包安装成功
- [ ] 数据加载正常
- [ ] 模型能正常加载
- [ ] 训练循环能运行

### 阶段 2: GRPO Baseline 复现 (2-3天)

**目标**: 复现 GRPO baseline，作为 SDPO 对比基准

**配置调整**:

```yaml
# 创建本地配置文件: verl/trainer/config/local_3090.yaml
defaults:
  - ppo_trainer
  - _self_

# 模型配置 - 使用小模型
actor_rollout_ref:
  model:
    path: Qwen/Qwen2.5-3B-Instruct  # 3B 模型
    enable_gradient_checkpointing: true
    use_remove_padding: true
  
  actor:
    ppo_mini_batch_size: 4
    ppo_micro_batch_size_per_gpu: 1
    use_dynamic_bsz: false
    entropy_coeff: 0.0
    use_kl_loss: false
    optim:
      lr: 1e-5
      lr_warmup_steps: 10
  
  rollout:
    name: vllm
    n: 4  # 每个问题采样 4 个响应
    temperature: 1.0
    gpu_memory_utilization: 0.3  # 为训练留出内存
    tensor_model_parallel_size: 1  # 单卡推理
    max_model_len: 2048
    val_kwargs:
      n: 4
      do_sample: true

# 数据配置
data:
  train_files: datasets/tooluse/train.parquet
  val_files: datasets/tooluse/test.parquet
  train_batch_size: 4
  max_prompt_length: 512
  max_response_length: 1024
  dataloader_num_workers: 4

# 算法配置
algorithm:
  adv_estimator: grpo
  norm_adv_by_std_in_grpo: true

# 训练配置
trainer:
  n_gpus_per_node: 8
  total_epochs: 3
  val_before_train: true
  val_check_interval: 50
  default_local_dir: ./outputs/grpo_baseline
```

**运行命令**:

```bash
# 运行 GRPO baseline
python -m verl.trainer.main_ppo \
    --config-name=local_3090 \
    trainer.group_name=grpo-baseline-3090
```

**检查点**:
- [ ] 训练能稳定运行
- [ ] 验证集准确率有提升
- [ ] wandb 日志正常
- [ ] 保存检查点正常

### 阶段 3: SDPO 核心功能复现 (3-5天)

**目标**: 复现 SDPO 的核心自蒸馏功能

**配置调整**:

```yaml
# verl/trainer/config/local_sdpo_3090.yaml
defaults:
  - ppo_trainer
  - _self_

# 模型配置
actor_rollout_ref:
  model:
    path: Qwen/Qwen2.5-3B-Instruct
    enable_gradient_checkpointing: true
    use_remove_padding: true
  
  actor:
    ppo_mini_batch_size: 4
    ppo_micro_batch_size_per_gpu: 1
    policy_loss:
      loss_mode: sdpo  # 启用 SDPO
    self_distillation:
      full_logit_distillation: true
      alpha: 0.5  # JSD 散度
      success_reward_threshold: 1.0
      teacher_regularization: ema
      teacher_update_rate: 0.05
      distillation_topk: 50  # 减少 topk 以节省内存
      max_reprompt_len: 2048  # 缩短 reprompt 长度
      is_clip: 2.0
      dont_reprompt_on_self_success: true
      include_environment_feedback: false
    optim:
      lr: 1e-5
      lr_warmup_steps: 10
  
  rollout:
    name: vllm
    n: 4
    temperature: 1.0
    gpu_memory_utilization: 0.3
    tensor_model_parallel_size: 1
    max_model_len: 2048
    calculate_log_probs: true
    val_kwargs:
      n: 4
      do_sample: true

# 数据配置
data:
  train_files: datasets/tooluse/train.parquet
  val_files: datasets/tooluse/test.parquet
  train_batch_size: 4
  max_prompt_length: 512
  max_response_length: 1024

# 算法配置
algorithm:
  adv_estimator: grpo
  norm_adv_by_std_in_grpo: false
  rollout_correction:
    rollout_is: token
    rollout_is_threshold: 2.0

# 训练配置
trainer:
  n_gpus_per_node: 8
  total_epochs: 3
  default_local_dir: ./outputs/sdpo
```

**运行命令**:

```bash
# 运行 SDPO
python -m verl.trainer.main_ppo \
    --config-name=local_sdpo_3090 \
    trainer.group_name=sdpo-3090
```

**检查点**:
- [ ] SDPO 损失计算正常
- [ ] Teacher EMA 更新正常
- [ ] 验证集准确率优于 GRPO
- [ ] self_distillation 指标正常

### 阶段 4: 完整实验复现 (5-7天)

**目标**: 在多个数据集上复现论文结果

**实验矩阵**:

```bash
# 4.1 无丰富反馈实验
for dataset in tooluse sciknoweval/chemistry sciknoweval/biology; do
    # GRPO baseline
    python -m verl.trainer.main_ppo \
        --config-name=local_3090 \
        data.train_files=datasets/${dataset}/train.parquet \
        data.val_files=datasets/${dataset}/test.parquet \
        trainer.group_name=grpo-${dataset}
    
    # SDPO
    python -m verl.trainer.main_ppo \
        --config-name=local_sdpo_3090 \
        data.train_files=datasets/${dataset}/train.parquet \
        data.val_files=datasets/${dataset}/test.parquet \
        trainer.group_name=sdpo-${dataset}
done

# 4.2 有丰富反馈实验 (LiveCodeBench)
# 需要启用环境反馈
python -m verl.trainer.main_ppo \
    --config-name=local_sdpo_3090 \
    data.train_files=datasets/lcb_v6/train.parquet \
    data.val_files=datasets/lcb_v6/test.parquet \
    actor_rollout_ref.actor.self_distillation.include_environment_feedback=true \
    actor_rollout_ref.actor.self_distillation.alpha=1.0 \
    trainer.group_name=sdpo-lcb-feedback
```

**检查点**:
- [ ] 所有数据集训练完成
- [ ] 结果与论文趋势一致
- [ ] 生成结果分析报告

### 阶段 5: 消融实验 (3-5天)

**目标**: 验证 SDPO 各组件的有效性

```bash
# 5.1 Alpha 参数消融
for alpha in 0.0 0.5 1.0; do
    python -m verl.trainer.main_ppo \
        --config-name=local_sdpo_3090 \
        actor_rollout_ref.actor.self_distillation.alpha=${alpha} \
        trainer.group_name=sdpo-alpha-${alpha}
done

# 5.2 EMA 更新率消融
for rate in 0.01 0.05 0.1; do
    python -m verl.trainer.main_ppo \
        --config-name=local_sdpo_3090 \
        actor_rollout_ref.actor.self_distillation.teacher_update_rate=${rate} \
        trainer.group_name=sdpo-ema-${rate}
done

# 5.3 Top-K 消融
for topk in 20 50 100; do
    python -m verl.trainer.main_ppo \
        --config-name=local_sdpo_3090 \
        actor_rollout_ref.actor.self_distillation.distillation_topk=${topk} \
        trainer.group_name=sdpo-topk-${topk}
done
```

---

## 4. 关键参数调整

### 4.1 显存优化参数

```yaml
# 必须启用的显存优化
actor_rollout_ref:
  model:
    enable_gradient_checkpointing: true  # 必须
    use_remove_padding: true  # 必须
  
  actor:
    use_dynamic_bsz: false  # 3090 建议关闭
    entropy_checkpointing: true  # 可选，进一步减少内存
  
  rollout:
    gpu_memory_utilization: 0.3  # 为训练留出内存
    enforce_eager: true  # 禁用 CUDA graph 以节省内存
    free_cache_engine: true  # 训练时释放 KV cache
```

### 4.2 Batch Size 调整策略

```
原始配置 (A100 80GB):
- train_batch_size = 32
- rollout_n = 8
- ppo_mini_batch_size = 32

3090 调整:
- train_batch_size = 4-8
- rollout_n = 4
- ppo_mini_batch_size = 4
- ppo_micro_batch_size_per_gpu = 1

梯度累积 (如果需要更大有效 batch):
- gradient_accumulation_steps = 4-8
- effective_batch = micro_batch * accumulation * n_gpus
```

### 4.3 序列长度调整

```yaml
# 原始配置
data:
  max_prompt_length: 2048
  max_response_length: 8192

# 3090 调整
data:
  max_prompt_length: 512
  max_response_length: 1024

# SDPO 特有
actor_rollout_ref:
  actor:
    self_distillation:
      max_reprompt_len: 2048  # 从 10240 减少
```

### 4.4 vLLM 配置优化

```yaml
actor_rollout_ref:
  rollout:
    # 减少 KV cache 内存
    gpu_memory_utilization: 0.3
    
    # 使用 FP16 而非 BF16 (3090 对 FP16 支持更好)
    dtype: half
    
    # 禁用 CUDA graph 以节省内存
    enforce_eager: true
    
    # 减少最大序列长度
    max_model_len: 2048
    
    # 禁用 chunked prefill (减少内存碎片)
    enable_chunked_prefill: false
    
    # 禁用 prefix caching (减少内存)
    enable_prefix_caching: false
```

---

## 5. 预期问题与解决方案

### 5.1 显存不足 (OOM)

**症状**: RuntimeError: CUDA out of memory

**解决方案**:

```bash
# 方案 1: 减小 batch size
data.train_batch_size=2
actor_rollout_ref.rollout.n=2

# 方案 2: 减小序列长度
data.max_prompt_length=256
data.max_response_length=512

# 方案 3: 使用更小的模型
actor_rollout_ref.model.path=Qwen/Qwen2.5-1.5B-Instruct

# 方案 4: 启用更多内存优化
actor_rollout_ref.model.enable_gradient_checkpointing=true
actor_rollout_ref.model.enable_activation_offload=true
```

### 5.2 训练速度慢

**症状**: 每步训练时间过长

**解决方案**:

```bash
# 方案 1: 使用更高效的推理引擎
pip install vllm==0.8.4  # 或更新版本

# 方案 2: 调整 vLLM 配置
actor_rollout_ref.rollout.gpu_memory_utilization=0.4
actor_rollout_ref.rollout.max_num_batched_tokens=4096

# 方案 3: 减少验证频率
trainer.val_check_interval=100

# 方案 4: 使用 torch.compile
actor_rollout_ref.actor.use_torch_compile=true
```

### 5.3 训练不稳定

**症状**: Loss 震荡或 NaN

**解决方案**:

```yaml
# 方案 1: 降低学习率
actor_rollout_ref.actor.optim.lr: 5e-6

# 方案 2: 增加 warmup
actor_rollout_ref.actor.optim.lr_warmup_steps: 20

# 方案 3: 调整 SDPO 参数
actor_rollout_ref.actor.self_distillation:
  alpha: 0.5  # 使用 JSD 而非 Reverse KL
  teacher_update_rate: 0.02  # 更慢的 EMA
  is_clip: 1.5  # 更保守的 IS 裁剪

# 方案 4: 添加梯度裁剪
actor_rollout_ref.actor.grad_clip: 0.5
```

### 5.4 数据加载问题

**症状**: 数据加载慢或格式错误

**解决方案**:

```bash
# 方案 1: 检查数据格式
python -c "
import pandas as pd
df = pd.read_parquet('datasets/tooluse/train.parquet')
print(df.columns)
print(df.head())
"

# 方案 2: 重新预处理数据
python data/preprocess.py --data_source datasets/tooluse

# 方案 3: 减少数据加载 workers
data.dataloader_num_workers=2
```

---

## 6. 验证指标与检查点

### 6.1 关键监控指标

```python
# 训练指标
- actor/pg_loss: 策略梯度损失
- actor/entropy: 策略熵
- actor/grad_norm: 梯度范数
- actor/ppo_kl: KL 散度

# SDPO 特有指标
- self_distillation/success_group_fraction: 有成功案例的组比例
- self_distillation/success_sample_fraction: 成功样本比例
- self_distillation/feedback_used_fraction: 使用反馈的比例

# 验证指标
- val-core/*/acc/mean@4: 验证集准确率
- val-core/*/acc/mean@16: 16次采样准确率
```

### 6.2 成功标准

| 阶段 | 指标 | 目标值 |
|------|------|--------|
| 阶段 2 | GRPO 训练收敛 | Loss 下降，准确率提升 |
| 阶段 3 | SDPO 优于 GRPO | 准确率提升 3-5% |
| 阶段 4 | 多数据集验证 | 趋势与论文一致 |
| 阶段 5 | 消融实验 | 各组件贡献符合预期 |

### 6.3 结果记录模板

```markdown
## 实验结果记录

### 日期: YYYY-MM-DD
### 配置: [配置名称]

| 数据集 | 方法 | 准确率@1 | 准确率@4 | 训练时间 |
|--------|------|----------|----------|----------|
| tooluse | GRPO | XX% | XX% | Xh |
| tooluse | SDPO | XX% | XX% | Xh |

### 观察:
- [记录观察到的现象]

### 问题:
- [记录遇到的问题]

### 下一步:
- [计划的改进]
```

---

## 附录: 快速启动脚本

### A.1 最小验证脚本

```bash
#!/bin/bash
# scripts/quick_test.sh

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH=/home/chenyizhou/SDPO:$PYTHONPATH

python -m verl.trainer.main_ppo \
    --config-name=ppo_trainer \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
    data.train_files=datasets/tooluse/train.parquet \
    data.val_files=datasets/tooluse/test.parquet \
    data.train_batch_size=2 \
    data.max_prompt_length=128 \
    data.max_response_length=256 \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    trainer.n_gpus_per_node=8 \
    trainer.total_epochs=1 \
    trainer.val_before_train=true \
    trainer.default_local_dir=./outputs/quick_test
```

### A.2 完整 SDPO 训练脚本

```bash
#!/bin/bash
# scripts/run_sdpo_3090.sh

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH=/home/chenyizhou/SDPO:$PYTHONPATH

MODEL_PATH=${1:-"Qwen/Qwen2.5-3B-Instruct"}
DATA_PATH=${2:-"datasets/tooluse"}

python -m verl.trainer.main_ppo \
    --config-name=local_sdpo_3090 \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    data.train_files=${DATA_PATH}/train.parquet \
    data.val_files=${DATA_PATH}/test.parquet \
    trainer.group_name=sdpo-3090-$(basename ${MODEL_PATH})-$(basename ${DATA_PATH})
```

---

**预计总时间**: 2-3 周（含调试和消融实验）

**下一步**: 开始执行阶段 1，验证环境配置
