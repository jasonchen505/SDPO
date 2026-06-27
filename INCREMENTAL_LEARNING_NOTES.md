# SDPO 学习增量笔记

> 本文档记录在复现和学习SDPO项目过程中，对比之前分析新学到的知识点。

---

## 目录

1. [工程实践新发现](#1-工程实践新发现)
2. [算法细节深入理解](#2-算法细节深入理解)
3. [配置调优经验](#3-配置调优经验)
4. [问题排查记录](#4-问题排查记录)
5. [代码实现洞察](#5-代码实现洞察)

---

## 1. 工程实践新发现

### 1.1 FSDP 显存管理机制

**新学到的点**:

```python
# 之前理解: FSDP 只是简单的参数分片
# 新理解: FSDP 有复杂的显存管理策略

# FSDP 显存组成:
# 1. 分片参数 (Sharded Parameters): 每卡只存 1/N
# 2. 全量参数 (Unsharded Parameters): 前向/反向时临时聚合
# 3. 梯度 (Gradients): 分片存储
# 4. 优化器状态 (Optimizer States): 分片存储

# 关键配置:
from torch.distributed.fsdp import ShardingStrategy

# FULL_SHARD: 最省内存，但通信开销大
# SHARD_GRAD_OP: 平衡内存和通信
# NO_SHARD: 等同于 DDP

FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,  # SDPO 使用
    mixed_precision=MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    ),
    auto_wrap_policy=transformer_auto_wrap_policy,
    backward_prefetch=BackwardPrefetch.BACKWARD_PRE,  # 预取优化
    forward_prefetch=True,  # 前向预取
)
```

**实际影响**:
- 3090 上使用 FSDP 可以训练 7B 模型
- 但需要 carefully 调整 micro batch size
- 通信开销可能成为瓶颈

### 1.2 vLLM 与训练的显存竞争

**新学到的点**:

```python
# 之前理解: vLLM 只用于推理，与训练独立
# 新理解: vLLM 和训练共享 GPU 显存，存在竞争

# SDPO 的 hybrid engine 设计:
# 1. 生成阶段: vLLM 使用 GPU 进行推理
# 2. 训练阶段: FSDP 使用 GPU 进行训练
# 3. 需要在两个阶段之间切换显存分配

# 关键配置:
rollout:
  gpu_memory_utilization: 0.3  # 只分配 30% 给 vLLM
  free_cache_engine: True  # 训练时释放 KV cache

# 3090 上的策略:
# - 降低 gpu_memory_utilization (0.2-0.3)
# - 启用 free_cache_engine
# - 使用 enforce_eager 禁用 CUDA graph
```

**实际影响**:
- 显存分配需要精心平衡
- 生成和训练不能同时进行
- batch size 受限于两者中需求更大的一方

### 1.3 Gradient Checkpointing 的实际效果

**新学到的点**:

```python
# 之前理解: Gradient Checkpointing 只是简单地用计算换内存
# 新理解: 有多种策略，效果差异很大

# 策略 1: 全局 checkpointing
model.gradient_checkpointing_enable()
# 效果: 减少约 60-70% 激活值内存
# 代价: 增加约 30% 计算时间

# 策略 2: 选择性 checkpointing (SDPO 使用)
# 只对特定层使用 checkpointing
# 在 verl/workers/actor/dp_actor.py:358
if not self.config.entropy_checkpointing:
    entropy = verl_F.entropy_from_logits(logits_rmpad)
else:
    entropy = torch.utils.checkpoint.checkpoint(
        self.compute_entropy_from_logits, logits_rmpad
    )

# 策略 3: 激活值 offload
model.enable_activation_offload = True
# 效果: 进一步减少 GPU 内存
# 代价: 需要 CPU-GPU 数据传输
```

**实际影响**:
- 3090 上必须启用
- 需要平衡内存和速度
- 某些操作（如 entropy 计算）单独 checkpoint

---

## 2. 算法细节深入理解

### 2.1 SDPO 损失的数值稳定性

**新学到的点**:

```python
# 之前理解: KL 散度计算是直接的
# 新理解: 需要很多数值稳定性的 tricks

# 问题 1: log(0) 导致 -inf
# 解决: 使用 log_softmax 而非 log(probs)
log_probs = F.log_softmax(logits, dim=-1)

# 问题 2: exp() 溢出
# 解决: clamp log ratio
negative_approx_kl = (student_log_probs - old_log_probs).detach()
negative_approx_kl = torch.clamp(negative_approx_kl, min=-20.0, max=20.0)
ratio = torch.exp(negative_approx_kl)

# 问题 3: Top-K 的 tail 计算
# verl/trainer/ppo/core_algos.py:1112-1118
def add_tail(log_probs: torch.Tensor) -> torch.Tensor:
    # 计算尾部概率: 1 - sum(top_k_probs)
    log_s = torch.logsumexp(log_probs, dim=-1, keepdim=True)
    log_s = torch.clamp(log_s, max=-1e-7)  # 防止 >= 0
    tail_log = torch.log(-torch.expm1(log_s))  # 使用 expm1 提高精度
    return torch.cat([log_probs, tail_log], dim=-1)

# 问题 4: JSD 的 mixture 计算
# verl/trainer/ppo/core_algos.py:1147-1160
alpha = torch.tensor(self_distillation_config.alpha, ...)
mixture_log_probs = torch.logsumexp(
    torch.stack([
        student_distill_log_probs + torch.log(1 - alpha),
        teacher_distill_log_probs + torch.log(alpha)
    ]),
    dim=0,
)
```

**实际影响**:
- 必须使用 log-space 计算
- 需要 clamp 防止极端值
- Top-K 的 tail 计算需要特殊处理

### 2.2 EMA Teacher 的更新时机

**新学到的点**:

```python
# 之前理解: EMA 在每个训练步后更新
# 新理解: 更新时机有讲究

# verl/workers/actor/dp_actor.py:919-920
# 只在梯度更新成功后才更新 teacher
if did_update:
    self._update_teacher()

# _update_teacher 的实现:
def _update_teacher(self) -> None:
    # 只在 SDPO 模式下更新
    if not self_distillation_cfg or loss_mode != "sdpo":
        return
    
    # 只在 EMA 模式下更新
    if teacher_regularization != "ema":
        return
    
    # EMA 更新公式
    for teacher_param, student_param in zip(
        self.teacher_module.parameters(),
        self.actor_module.parameters(),
    ):
        student_data = student_param.data.to(device=teacher_param.device)
        teacher_param.data.mul_(1.0 - update_rate).add_(
            student_data, alpha=update_rate
        )
```

**实际影响**:
- Teacher 更新需要与梯度更新同步
- 如果梯度更新失败（如 NaN），teacher 不更新
- 需要单独的 teacher_module

### 2.3 Self-Distillation Mask 的作用

**新学到的点**:

```python
# 之前理解: 所有样本都参与 SDPO 损失
# 新理解: 只有有反馈的样本才参与

# verl/trainer/ppo/ray_trainer.py:774-778
# 构建 mask: 有成功案例或有反馈的样本
self_distillation_mask = torch.tensor(
    [solution_strs[i] is not None or feedback_used[i] 
     for i in range(batch_size)],
    dtype=torch.float32,
    device=device
)

# 在损失计算中使用:
# verl/trainer/ppo/core_algos.py:1103-1104
loss_mask = response_mask
if self_distillation_mask is not None:
    loss_mask = loss_mask * self_distillation_mask.unsqueeze(1)

# 这意味着:
# - 没有成功案例且没有反馈的样本，SDPO 损失为 0
# - 这些样本只参与普通的 GRPO 损失
```

**实际影响**:
- SDPO 的有效性依赖于成功案例的比例
- 如果大多数样本没有成功案例，SDPO 效果有限
- 需要监控 success_sample_fraction 指标

---

## 3. 配置调优经验

### 3.1 Alpha 参数的实际效果

**新学到的点**:

```yaml
# 不同任务需要不同的 alpha

# 无丰富反馈任务 (如 math, tooluse):
alpha: 0.5  # JSD 散度
# 原因: 没有环境反馈，教师主要依赖成功案例
# JSD 更稳定，平衡 Forward/Reverse KL

# 有丰富反馈任务 (如 code with errors):
alpha: 1.0  # Reverse KL
# 原因: 有环境反馈，教师更可靠
# Reverse KL 让学生更信任教师

# 实验脚本证据:
# experiments/generalization/run_sdpo_all.sh
ALPHAS=(0.5)  # 无反馈任务

# experiments/rich_feedback/run_sdpo.sh
ALPHAS=(1.0)  # 有反馈任务
```

### 3.2 Top-K 与内存的关系

**新学到的点**:

```python
# Top-K 的内存开销:
# 需要存储: batch_size × seq_len × K × 2 (student + teacher)

# 原始配置: K=100
# 3090 调整: K=20-50

# 内存估算:
# 假设 batch=4, seq_len=1024, K=100
# 额外内存: 4 × 1024 × 100 × 4 bytes × 2 = 3.2 MB (可接受)

# 但如果使用 full logit:
# batch=4, seq_len=1024, vocab=150000
# 额外内存: 4 × 1024 × 150000 × 4 bytes × 2 = 4.9 GB (不可接受)

# 结论: Top-K 是必要的优化
```

### 3.3 Learning Rate 与 Warmup

**新学到的点**:

```yaml
# 原始配置:
optim:
  lr: 1e-5
  lr_warmup_steps: 10

# 3090 调整建议:
optim:
  lr: 5e-6  # 降低学习率
  lr_warmup_steps: 20  # 增加 warmup

# 原因:
# 1. 小 batch size 导致梯度估计方差大
# 2. 需要更保守的更新
# 3. Warmup 帮助稳定训练初期

# 学习率调度:
# 使用 linear warmup + cosine decay
# verl/trainer/config/optim/fsdp.yaml
scheduler:
  type: cosine
  min_lr: 1e-6
```

---

## 4. 问题排查记录

### 4.1 OOM 问题排查

**问题**: 训练启动时 OOM

**排查过程**:

```bash
# 1. 检查显存使用
nvidia-smi --query-gpu=memory.used,memory.total --format=csv

# 2. 使用 PyTorch 内存分析
import torch
print(f"Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(f"Cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")

# 3. 逐步减小 batch size
# batch=8 -> OOM
# batch=4 -> OOM
# batch=2 -> OK
```

**解决方案**:

```yaml
# 最终配置:
data:
  train_batch_size: 4
  max_prompt_length: 512
  max_response_length: 1024

actor_rollout_ref:
  rollout:
    gpu_memory_utilization: 0.25
    n: 4
  
  actor:
    ppo_micro_batch_size_per_gpu: 1
    use_dynamic_bsz: false
```

### 4.2 训练不稳定问题

**问题**: Loss 震荡，准确率不提升

**排查过程**:

```python
# 1. 检查梯度范数
for name, param in model.named_parameters():
    if param.grad is not None:
        grad_norm = param.grad.norm().item()
        if grad_norm > 10:
            print(f"Large gradient in {name}: {grad_norm}")

# 2. 检查 KL 散度
# 如果 KL 持续增大，说明策略偏离太远

# 3. 检查成功案例比例
# 如果 success_fraction < 0.1，SDPO 信号太弱
```

**解决方案**:

```yaml
# 降低学习率
actor_rollout_ref.actor.optim.lr: 5e-6

# 调整 SDPO 参数
actor_rollout_ref.actor.self_distillation:
  alpha: 0.5  # 使用 JSD
  teacher_update_rate: 0.02  # 更慢的 EMA
  is_clip: 1.5  # 更保守的 IS

# 添加梯度裁剪
actor_rollout_ref.actor.grad_clip: 0.5
```

### 4.3 速度慢问题

**问题**: 每步训练时间过长

**排查过程**:

```python
# 1. 使用 profiler
import torch.profiler

with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ],
    record_shapes=True,
) as prof:
    train_step()

print(prof.key_averages().table(sort_by="cuda_time_total"))

# 2. 分析瓶颈
# - 数据加载: CPU bound
# - 模型前向: GPU compute bound
# - 通信: GPU communication bound
```

**解决方案**:

```yaml
# 减少数据加载 workers
data:
  dataloader_num_workers: 4  # 从 8 减少

# 减少验证频率
trainer:
  val_check_interval: 100  # 从 50 增加

# 禁用不必要的功能
actor_rollout_ref.rollout:
  enforce_eager: true  # 禁用 CUDA graph
  enable_prefix_caching: false
```

---

## 5. 代码实现洞察

### 5.1 DataProto 的设计

**新学到的点**:

```python
# DataProto 是 verl 的核心数据结构
# 设计目标: 统一处理 tensor 和 non-tensor 数据

class DataProto:
    batch: TensorDict  # tensor 数据
    non_tensor_batch: dict  # non-tensor 数据
    meta_info: dict  # 元信息

# 使用示例:
data = DataProto.from_dict(
    tensors={"input_ids": input_ids, "attention_mask": attention_mask},
    non_tensors={"uid": uid_list, "raw_prompt": prompt_list},
)

# 关键方法:
data.split(micro_batch_size)  # 分割成 micro batches
data.to(device)  # 移动到 GPU
data.select(keys)  # 选择特定 keys
data.union(other)  # 合并两个 DataProto
```

### 5.2 Reward Manager 的扩展性

**新学到的点**:

```python
# Reward Manager 使用注册机制
# verl/workers/reward_manager/registry.py

@register("naive")
class NaiveRewardManager(AbstractRewardManager):
    def __call__(self, data: DataProto, return_dict: bool = True):
        # 计算奖励
        reward_tensor = torch.zeros_like(data.batch["responses"])
        
        for i in range(len(data)):
            # 解码响应
            response_str = self.tokenizer.decode(response_ids)
            
            # 计算分数
            score = self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
            )
            
            # 放置在响应末尾
            reward_tensor[i, valid_response_length - 1] = score
        
        return {"reward_tensor": reward_tensor, "reward_extra_info": extra_info}

# 扩展方式:
# 1. 创建新的 RewardManager 类
# 2. 使用 @register("my_reward") 装饰器
# 3. 在配置中指定 reward_manager.name
```

### 5.3 Teacher Template 的灵活性

**新学到的点**:

```python
# Teacher Template 是可配置的
# verl/workers/config/actor.py

@dataclass
class SelfDistillationConfig:
    # 模板使用 Python string format
    reprompt_template: str = (
        "{prompt}{solution}{feedback}\n\n"
        "Correctly solve the original question.\n"
    )
    
    solution_template: str = (
        "\nCorrect solution:\n\n"
        "{successful_previous_attempt}\n\n"
    )
    
    feedback_template: str = (
        "\nThe following is feedback from your unsuccessful earlier attempt:\n\n"
        "{feedback_raw}\n\n"
    )

# 可以自定义模板:
# 1. 添加更多上下文
# 2. 调整格式
# 3. 添加指令

# 实际使用:
reprompt_text = self_distillation_cfg.reprompt_template.format(
    prompt=prompt_texts[i],
    solution=solution_section,
    feedback=feedback_section,
)
```

### 5.4 Distributed Training 的协调机制

**新学到的点**:

```python
# Ray-based 分布式训练的协调机制

# 1. Resource Pool
resource_pool = RayResourcePool(
    process_on_nodes=[8],  # 8 GPUs
    use_gpu=True,
    max_colocate_count=3,  # actor, rollout, ref 共享
)

# 2. Worker Groups
# Actor 和 Rollout 共享 GPU (hybrid engine)
actor_rollout_wg = RayWorkerGroup(resource_pool=resource_pool)

# 3. 训练循环协调
def fit(self):
    for batch in dataloader:
        # 1. 生成 (使用 vLLM)
        gen_output = self.actor_rollout_wg.generate_sequences(gen_batch)
        
        # 2. 计算奖励
        reward = self.compute_reward(batch)
        
        # 3. 计算 log probs
        old_log_prob = self.compute_log_prob(batch)
        
        # 4. 更新策略 (使用 FSDP)
        actor_output = self.update_actor(batch)
        
        # 所有步骤在同一个 worker group 中协调
```

---

## 附录: 学习资源

### A. 有用的文章

1. **FSDP 详解**: https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html
2. **vLLM 架构**: https://blog.vllm.ai/2023/06/20/vllm.html
3. **RLHF 实践**: https://huggingface.co/blog/rlhf
4. **GRPO 论文**: https://arxiv.org/abs/2402.03300

### B. 调试技巧

```bash
# 1. 查看 GPU 使用
watch -n 1 nvidia-smi

# 2. 查看进程
ps aux | grep python

# 3. 查看日志
tail -f outputs/sdpo/*/run.log

# 4. 使用 wandb 查看训练曲线
wandb sync outputs/sdpo/wandb/offline-run-*
```

### C. 常用命令

```bash
# 环境激活
conda activate sdpo

# 项目目录
cd /home/chenyizhou/SDPO

# 快速测试
bash scripts/quick_test.sh

# 完整训练
bash scripts/run_sdpo_3090.sh

# 查看结果
python scripts/analyze_results.py --log_dir outputs/sdpo
```

---

**最后更新**: 复现阶段开始后持续更新
