# SDPO 项目面试准备指南

> 本文档为 LLM 算法实习面试准备，基于 SDPO (Self-Distillation Policy Optimization) 项目。

---

## 目录

1. [项目概述与核心贡献](#1-项目概述与核心贡献)
2. [LLM 后训练基础概念](#2-llm-后训练基础概念)
3. [SDPO 核心算法深度解析](#3-sdpo-核心算法深度解析)
4. [代码架构与实现细节](#4-代码架构与实现细节)
5. [面试高频考察点与深挖问题](#5-面试高频考察点与深挖问题)
6. [系统设计与工程实践](#6-系统设计与工程实践)
7. [相关工作对比分析](#7-相关工作对比分析)
8. [项目介绍话术模板](#8-项目介绍话术模板)

---

## 1. 项目概述与核心贡献

### 1.1 论文基本信息

- **标题**: Reinforcement Learning via Self-Distillation (SDPO)
- **作者**: Jonas Hübotter 等 (ETH Zurich, MPI, MIT, Stanford)
- **发表**: arXiv 2601.20802, 2026
- **代码**: 基于 verl 框架实现

### 1.2 解决的核心问题

**问题定义**: 当前 RLVR (Reinforcement Learning with Verifiable Rewards) 方法只使用标量结果奖励，存在严重的**信用分配瓶颈 (Credit Assignment Bottleneck)**。

```
传统 RLVR 流程:
Question → Model generates response → Verifier gives 0/1 reward
                                      ↑
                            只有最终结果，不知道哪里错了
```

**核心洞察**: 许多可验证环境实际上提供丰富的文本反馈（如运行时错误、评判解释），但现有方法忽略了这些信息。

### 1.3 核心贡献

1. **形式化 RLRF 设置**: 将 Reinforcement Learning with Rich Feedback (RLRF) 正式定义
2. **提出 SDPO 算法**: 利用模型自身的 in-context learning 能力进行信用分配
3. **Self-Teacher 范式**: 同一模型扮演两个角色 - 学生（初始尝试）和教师（反馈后反思）
4. **密集优势估计**: 从 1-bit 反馈扩展到 token-level 密集信号

---

## 2. LLM 后训练基础概念

### 2.1 后训练流程

```
Pre-training → SFT (Supervised Fine-Tuning) → RLHF/RLAIF/RLVR
                                                   ↑
                                            SDPO 在这个阶段
```

### 2.2 强化学习基础术语

| 术语 | 含义 | 在 LLM 中的对应 |
|------|------|----------------|
| Policy π_θ | 策略网络 | LLM 本身 |
| State s | 环境状态 | 当前已生成的 token 序列 |
| Action a | 动作 | 下一个生成的 token |
| Reward r | 奖励信号 | 任务正确性/质量评分 |
| Advantage A | 优势函数 | 相对基线的改进程度 |
| KL Divergence | 散度度量 | 新旧策略分布差异 |

### 2.3 主流 RL 算法对比

#### PPO (Proximal Policy Optimization)
```python
# PPO 损失函数
L_PPO = -E[min(r_t * A_t, clip(r_t, 1-ε, 1+ε) * A_t)]
# r_t = π_θ(a_t|s_t) / π_θ_old(a_t|s_t) 重要性采样比率
```

#### GRPO (Group Relative Policy Optimization)
```python
# DeepSeek 提出，不需要 Critic 网络
A_i = (r_i - mean(r_1...r_G)) / std(r_1...r_G)
# 同一问题的多个采样作为基线
```

#### REINFORCE++
```python
# 带 baseline 的 REINFORCE
A_i = r_i - baseline
# 使用 whitening 进行归一化
```

### 2.4 信用分配问题详解

**问题**: 给定一个长序列的 token 生成，只有最终奖励，如何知道每个 token 的贡献？

```
Token序列: [t1, t2, t3, ..., t_n]
最终奖励: 1 (正确) 或 0 (错误)

问题: 哪些 token 导致了成功/失败？
```

**现有方法的局限**:
- **Sequence-level**: 只有整体奖励，信号稀疏
- **Process Reward Model (PRM)**: 需要额外训练，标注成本高
- **Credit Assignment via Self-Distillation (SDPO)**: 利用模型自身能力

---

## 3. SDPO 核心算法深度解析

### 3.1 核心思想

**Self-Teacher 定义**: 给定问题 x 和反馈 f，模型自身作为教师 π_θ(·|x, f)

```
学生视角: π_θ(y|x)           → 只看问题
教师视角: π_θ(y|x, f)        → 看问题 + 反馈（成功案例/错误信息）
```

**关键洞察**: 教师因为看到了额外信息，所以能更好地判断学生哪里做错了。

### 3.2 数学形式化

#### SDPO 损失函数
```math
L_SDPO(θ) := Σ_t KL(π_θ(·|x, y_{<t}) || stopgrad(π_θ(·|x, f, y_{<t})))
```

**直观理解**:
- 学生分布: π_θ(·|x, y_{<t}) - 当前策略
- 教师分布: π_θ(·|x, f, y_{<t}) - 看到反馈后的策略
- 目标: 让学生向教师学习，但教师不回传梯度

#### 梯度推导
```math
∇L_SDPO(θ) = E_{y~π_θ(·|x)}[Σ_t E_{ŷ_t~π_θ(·|x,y_{<t})}[log(π_θ(ŷ_t|x,y_{<t}) / π_θ(ŷ_t|x,f,y_{<t})) · ∇_θ log π_θ(ŷ_t|x,y_{<t})]]
```

**与 GRPO 的对比**:
```python
# GRPO Advantage
A_i_t^GRPO = r_i - mean(r_1...r_G)  # 常数，与 t 无关

# SDPO Advantage
A_i_t^SDPO(ŷ_{i,t}) = log(π_θ(ŷ_{i,t}|x,f,y_{<t}) / π_θ(ŷ_{i,t}|x,y_{<t}))
# 与 token 位置 t 相关，密集信号
```

### 3.3 算法流程

```python
# Algorithm 1: SDPO
def sdpo_training_loop(model, dataset, num_rollouts=G):
    while not converged:
        # 1. 采样问题
        x = sample(dataset)
        
        # 2. 学生生成多个响应
        responses = [model.generate(x) for _ in range(num_rollouts)]
        
        # 3. 获取反馈（环境反馈 + 成功案例）
        feedbacks = get_feedback(responses)  # 包含运行时错误、成功演示等
        
        # 4. 构建教师输入
        teacher_inputs = build_teacher_prompt(x, responses, feedbacks)
        
        # 5. 计算教师 log-probs（不回传梯度）
        with torch.no_grad():
            teacher_log_probs = model.log_prob(teacher_inputs, responses)
        
        # 6. 计算学生 log-probs
        student_log_probs = model.log_prob(x, responses)
        
        # 7. 计算 SDPO 损失
        loss = kl_divergence(student_log_probs, teacher_log_probs)
        
        # 8. 更新模型
        loss.backward()
        optimizer.step()
```

### 3.4 教师模板设计

```python
# 教师的输入模板
teacher_template = """
{prompt}

Correct solution:
{successful_previous_attempt}  # 如果有成功案例

The following is feedback from your unsuccessful earlier attempt:
{environment_output}  # 如果有环境反馈

Correctly solve the original question.
"""

# 学生的原始响应作为 target
# 计算 teacher 在该 target 上的 log-probs
```

### 3.5 稳定性改进

#### 1. EMA Teacher (Exponential Moving Average)
```python
# 防止教师向学生回归
teacher_param = (1 - α) * teacher_param + α * student_param
# α = 0.05 是常用值
```

#### 2. Trust-Region Teacher
```python
# 插值当前教师和初始教师
teacher_logits = mix_coef * current_teacher_logits + (1 - mix_coef) * initial_teacher_logits
```

#### 3. JSD (Jensen-Shannon Divergence)
```python
# 使用对称 KL 散度，比单向 KL 更稳定
JSD = 0.5 * KL(student || mixture) + 0.5 * KL(teacher || mixture)
# mixture = 0.5 * student + 0.5 * teacher
```

### 3.6 Top-K 近似

```python
# 内存优化：只计算 top-K logits
K = 100  # 常用值

# 1. 获取 student 的 top-K logits
topk_student_logits, topk_indices = torch.topk(student_logits, K)

# 2. 获取 teacher 对应位置的 logits
topk_teacher_logits = torch.gather(teacher_logits, dim=-1, index=topk_indices)

# 3. 添加 tail bucket（尾部概率）
tail_student = log(1 - sum(exp(topk_student_logits)))
tail_teacher = log(1 - sum(exp(topk_teacher_logits)))
```

---

## 4. 代码架构与实现细节

### 4.1 项目结构

```
SDPO/
├── verl/                      # 核心框架
│   ├── trainer/               # 训练器
│   │   ├── ppo/
│   │   │   ├── core_algos.py  # 核心算法实现
│   │   │   ├── ray_trainer.py # 分布式训练主循环
│   │   │   └── reward.py      # 奖励计算
│   │   └── config/            # 配置文件
│   └── workers/               # Worker 实现
│       ├── actor/
│       │   └── dp_actor.py    # Actor 实现（含 SDPO）
│       └── reward_manager/    # 奖励管理
├── data/                      # 数据处理
├── experiments/               # 实验脚本
└── paper/                     # 论文 LaTeX
```

### 4.2 核心代码路径

| 功能 | 文件位置 | 关键函数/类 |
|------|----------|-------------|
| SDPO 损失计算 | `verl/trainer/ppo/core_algos.py:1085-1188` | `compute_self_distillation_loss()` |
| Actor 训练 | `verl/workers/actor/dp_actor.py:676-921` | `DataParallelPPOActor.update_policy()` |
| 训练主循环 | `verl/trainer/ppo/ray_trainer.py` | `RayPPOTrainer` |
| 自蒸馏配置 | `verl/workers/config/actor.py:39-113` | `SelfDistillationConfig` |
| 教师构建 | `verl/trainer/ppo/ray_trainer.py:672-796` | `_maybe_build_self_distillation_batch()` |

### 4.3 SDPO 损失函数实现详解

```python
# verl/trainer/ppo/core_algos.py:1085-1188
def compute_self_distillation_loss(
    student_log_probs: torch.Tensor,      # 学生 log-probs
    teacher_log_probs: torch.Tensor,      # 教师 log-probs
    response_mask: torch.Tensor,          # 响应 mask
    self_distillation_config: Any,        # 配置
    old_log_probs: Optional[torch.Tensor] = None,  # 旧策略 log-probs
    student_all_log_probs: Optional[torch.Tensor] = None,  # 全分布
    teacher_all_log_probs: Optional[torch.Tensor] = None,
    student_topk_log_probs: Optional[torch.Tensor] = None,  # top-K
    teacher_topk_log_probs: Optional[torch.Tensor] = None,
    self_distillation_mask: Optional[torch.Tensor] = None,
    loss_agg_mode: str = "token-mean",
    rollout_is_weights: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    
    # 1. 确定损失掩码
    loss_mask = response_mask
    if self_distillation_mask is not None:
        loss_mask = loss_mask * self_distillation_mask.unsqueeze(1)
    
    # 2. Full Logit Distillation
    if self_distillation_config.full_logit_distillation:
        use_topk = self_distillation_config.distillation_topk is not None
        
        if use_topk:
            # Top-K 近似
            student_distill_log_probs = student_topk_log_probs
            teacher_distill_log_probs = teacher_topk_log_probs
            
            if self_distillation_config.distillation_add_tail:
                # 添加 tail bucket
                student_distill_log_probs = add_tail(student_distill_log_probs)
                teacher_distill_log_probs = add_tail(teacher_distill_log_probs)
        else:
            # 全分布
            student_distill_log_probs = student_all_log_probs
            teacher_distill_log_probs = teacher_all_log_probs
        
        # 3. 计算 KL 散度
        alpha = self_distillation_config.alpha
        
        if alpha == 0.0:
            # Forward KL: KL(student || teacher)
            kl_loss = F.kl_div(student, teacher, log_target=True)
        elif alpha == 1.0:
            # Reverse KL: KL(teacher || student)
            kl_loss = F.kl_div(teacher, student, log_target=True)
        else:
            # JSD: α * KL(teacher || mixture) + (1-α) * KL(student || mixture)
            mixture = logsumexp([student + log(1-α), teacher + log(α)])
            kl_loss = α * KL(mixture, teacher) + (1-α) * KL(mixture, student)
        
        per_token_loss = kl_loss.sum(-1)  # 对 vocab 维度求和
    
    # 4. Importance Sampling 修正
    if self_distillation_config.is_clip is not None:
        ratio = exp(student_log_probs - old_log_probs).clamp(max=is_clip)
        per_token_loss = per_token_loss * ratio
    
    # 5. 聚合损失
    loss = agg_loss(per_token_loss, loss_mask, loss_agg_mode)
    
    return loss, metrics
```

### 4.4 教师构建流程

```python
# verl/trainer/ppo/ray_trainer.py:672-796
def _maybe_build_self_distillation_batch(
    self,
    batch: DataProto,
    reward_tensor: torch.Tensor,
    reward_extra_infos_dict: Optional[dict] = None,
) -> Optional[tuple[DataProto, dict[str, float]]]:
    
    # 1. 提取反馈信息
    feedback_list = self._collect_feedback(
        include_environment_feedback=self_distillation_cfg.include_environment_feedback,
        reward_extra_infos_dict=reward_extra_infos_dict,
        batch_size=batch_size,
    )
    
    # 2. 收集成功案例
    success_by_uid = self._collect_solutions_by_uid(
        batch, reward_tensor, 
        success_reward_threshold=self_distillation_cfg.success_reward_threshold
    )
    
    # 3. 获取解决方案
    solution_strs = [
        self._get_solution(
            i, success_by_uid, batch.non_tensor_batch["uid"],
            response_texts,
            self_distillation_cfg.dont_reprompt_on_self_success,
            self_distillation_cfg.get("remove_thinking_from_demonstration", False),
        )
        for i in range(batch_size)
    ]
    
    # 4. 构建教师消息
    def _build_teacher_message(i: int) -> list[dict]:
        has_solution = solution_strs[i] is not None
        has_feedback = feedback_list[i] is not None
        
        # 构建解决方案部分
        solution_section = ""
        if has_solution:
            solution_section = self_distillation_cfg.solution_template.format(
                successful_previous_attempt=solution_strs[i]
            )
        
        # 构建反馈部分
        feedback_section = ""
        if use_feedback:
            feedback_section = self_distillation_cfg.feedback_template.format(
                feedback_raw=feedback_list[i]
            )
        
        # 组合
        reprompt_text = self_distillation_cfg.reprompt_template.format(
            prompt=prompt_texts[i],
            solution=solution_section,
            feedback=feedback_section,
        )
        
        return system_messages + [{"role": "user", "content": reprompt_text}]
    
    # 5. Tokenize 教师输入
    teacher_prompt = self.tokenizer.apply_chat_template(
        messages, tokenize=True, return_tensors="pt",
        max_length=self_distillation_cfg.max_reprompt_len,
        padding=True, truncation=True,
    )
    
    # 6. 拼接学生响应
    teacher_input_ids = torch.cat([teacher_prompt["input_ids"], responses], dim=1)
    teacher_attention_mask = torch.cat([teacher_prompt["attention_mask"], response_mask], dim=1)
    
    return DataProto.from_dict(tensors={
        "teacher_input_ids": teacher_input_ids,
        "teacher_attention_mask": teacher_attention_mask,
        "teacher_position_ids": teacher_position_ids,
        "self_distillation_mask": self_distillation_mask,
    }), metrics
```

### 4.5 配置参数详解

```python
# verl/workers/config/actor.py
@dataclass
class SelfDistillationConfig(BaseConfig):
    # 核心设置
    full_logit_distillation: bool = True      # 是否使用全分布 KL
    alpha: float = 0.0                        # KL 插值系数
    # 0.0 = Forward KL, 1.0 = Reverse KL, 0.5 = JSD
    
    success_reward_threshold: float = 1.0     # 成功判定阈值
    
    teacher_regularization: str = "ema"       # 教师正则化
    # "ema": 指数移动平均
    # "trust-region": 与初始教师插值
    
    teacher_update_rate: float = 0.05         # EMA 更新率
    
    distillation_topk: Optional[int] = None   # Top-K 近似
    distillation_add_tail: bool = True        # 添加 tail bucket
    
    max_reprompt_len: int = 10240             # 教师输入最大长度
    reprompt_truncation: str = "right"        # 截断方式
    
    dont_reprompt_on_self_success: bool = False  # 不用自己的成功案例
    remove_thinking_from_demonstration: bool = False  # 移除思考过程
    
    is_clip: Optional[float] = None           # IS 裁剪
    
    # 模板设置
    reprompt_template: str = "..."
    solution_template: str = "..."
    feedback_template: str = "..."
    
    include_environment_feedback: bool = False  # 是否包含环境反馈
    environment_feedback_only_without_solution: bool = False  # 仅无解时用反馈
```

---

## 5. 面试高频考察点与深挖问题

### 5.1 基础概念类

#### Q1: 什么是 RLHF？和 RLVR 有什么区别？

**标准答案**:
```
RLHF (Reinforcement Learning from Human Feedback):
- 使用人类偏好数据训练奖励模型
- 奖励模型是神经网络，可能有偏差
- 适用于开放式生成任务

RLVR (Reinforcement Learning with Verifiable Rewards):
- 使用可验证的规则计算奖励
- 奖励是确定性的（0/1 或精确分数）
- 适用于数学、代码等有标准答案的任务

SDPO 属于 RLRF (Rich Feedback)，是 RLVR 的扩展：
- 不仅用标量奖励，还利用环境提供的文本反馈
- 将反馈转化为密集的 token-level 信号
```

#### Q2: 解释 PPO 的核心思想

**标准答案**:
```
PPO (Proximal Policy Optimization) 核心思想：

1. 重要性采样 (Importance Sampling):
   r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)
   允许使用旧数据更新新策略

2. 裁剪机制 (Clipping):
   L_PPO = -E[min(r_t * A_t, clip(r_t, 1-ε, 1+ε) * A_t)]
   防止策略更新过大

3. 优势函数估计:
   通常使用 GAE (Generalized Advantage Estimation)
   A_t = Σ_{l=0}^{T-t} (γλ)^l δ_{t+l}
   其中 δ_t = r_t + γV(s_{t+1}) - V(s_t)

4. 多轮更新:
   同一批数据可以进行多个 epoch 的更新
   通过裁剪保证每次更新不会太大
```

#### Q3: GRPO 和 PPO 的主要区别是什么？

**标准答案**:
```
GRPO (Group Relative Policy Optimization) vs PPO:

1. 不需要 Critic 网络:
   - PPO: 需要额外的 Value 网络估计基线
   - GRPO: 使用同组其他采样的平均奖励作为基线

2. 优势计算:
   - PPO: A_t = Σ (TD error)
   - GRPO: A_i = (r_i - mean(r_group)) / std(r_group)

3. 采样方式:
   - PPO: 每个问题通常采样 1 个响应
   - GRPO: 每个问题采样 G 个响应（如 8-16 个）

4. 计算效率:
   - GRPO 更简单，不需要训练 Value 网络
   - 但需要更多采样来估计基线

5. 适用场景:
   - GRPO 更适合有明确奖励的任务（数学、代码）
   - PPO 更通用，适合稀疏奖励场景
```

### 5.2 SDPO 算法深挖类

#### Q4: SDPO 如何解决信用分配问题？

**深挖点**:
```
1. 传统方法的局限:
   - Sequence-level reward: 只知道整体对错
   - 需要 PRM: 标注成本高，泛化性差

2. SDPO 的解决方案:
   - 利用模型的 in-context learning 能力
   - 教师看到反馈后，能 retrospectively 判断哪里错了
   - 通过 KL(student || teacher) 获得 token-level 信号

3. 为什么有效:
   - 教师和学生是同一模型，只是输入不同
   - 教师的额外信息（反馈）提供了"事后诸葛亮"的视角
   - 这种能力来自于预训练阶段的 in-context learning

4. 技术实现:
   - 教师输入 = 原始问题 + 反馈（成功案例/错误信息）
   - 学生输入 = 原始问题
   - 损失 = KL(学生分布 || 教师分布)
```

**代码细节**:
```python
# 教师构建的关键
teacher_input = f"""
{original_prompt}

Correct solution:
{successful_response}  # 来自同一组其他采样

The following is feedback from your unsuccessful earlier attempt:
{environment_error}  # 如编译错误、测试失败信息

Correctly solve the original question.
"""
```

#### Q5: 解释 SDPO 损失函数的数学形式

**深挖点**:
```math
L_SDPO(θ) = Σ_t KL(π_θ(·|x, y_{<t}) || stopgrad(π_θ(·|x, f, y_{<t})))
```

**逐项解释**:
```
1. π_θ(·|x, y_{<t}): 学生分布
   - 输入: 问题 x + 已生成的 token y_{<t}
   - 输出: 下一个 token 的概率分布

2. stopgrad(π_θ(·|x, f, y_{<t})): 教师分布
   - 输入: 问题 x + 反馈 f + 已生成的 token y_{<t}
   - stopgrad: 不回传梯度，防止教师向学生回归
   - 这是"目标分布"，学生要向它学习

3. KL 散度:
   - 度量两个分布的差异
   - 最小化 KL = 让学生分布逼近教师分布
   - 教师因为有额外信息，分布更好

4. Σ_t: 对所有 token 位置求和
   - 这就是"密集信号"的来源
   - 每个 token 都有独立的学习信号
```

#### Q6: 为什么需要 stop_grad？

**深挖点**:
```
问题: 如果不加 stop_grad 会怎样？

1. 梯度会流向教师:
   - 教师和学生是同一模型
   - 如果教师也更新，会向学生方向移动
   - 最终教师和学生会收敛到相同分布
   - 失去了"教师指导学生"的意义

2. 数学形式:
   - 有 stop_grad: ∇L = ∇_θ KL(π_student || π_teacher_fixed)
   - 无 stop_grad: ∇L = ∇_θ KL(π_student || π_teacher) + ∇_θ KL(...)
   
3. 实际效果:
   - 有 stop_grad: 教师保持稳定，学生向教师学习
   - 无 stop_grad: 教师被学生"带跑"，失去指导作用

4. 类比:
   - 类似于 DQN 中的 target network
   - 或者 BYOL 中的 momentum encoder
```

#### Q7: Alpha 参数的作用是什么？不同取值有什么影响？

**深挖点**:
```python
# Alpha 控制 KL 散度的类型
alpha = 0.0  # Forward KL: KL(student || teacher)
alpha = 1.0  # Reverse KL: KL(teacher || student)
alpha = 0.5  # JSD: 对称散度

# 不同 KL 的特性:

1. Forward KL (alpha=0):
   L = KL(student || teacher) = Σ student(x) * log(student(x)/teacher(x))
   - 模式覆盖 (mode-covering)
   - 学生会尝试覆盖教师的所有模式
   - 可能生成更多样化的输出
   - 但可能包含教师不会生成的低质量输出

2. Reverse KL (alpha=1):
   L = KL(teacher || student) = Σ teacher(x) * log(teacher(x)/student(x))
   - 模式寻求 (mode-seeking)
   - 学生会集中在教师的高概率区域
   - 更保守，避免低质量输出
   - 但可能多样性不足

3. JSD (alpha=0.5):
   L = 0.5 * KL(student || mixture) + 0.5 * KL(teacher || mixture)
   - 平衡多样性和质量
   - 训练更稳定
   - 论文中使用的默认值

# 实验结果:
- alpha=0.5 (JSD) 在大多数任务上表现最好
- alpha=0.0 和 alpha=1.0 可能在特定任务上有优势
```

#### Q8: EMA Teacher 和 Trust-Region Teacher 的区别

**深挖点**:
```python
# EMA Teacher (指数移动平均)
teacher_param = (1 - α) * teacher_param + α * student_param
# α = 0.05 (默认)

# 特点:
1. 教师缓慢向学生方向移动
2. 提供稳定的训练目标
3. 计算简单，只需额外的参数更新
4. 类似于 momentum 的思想

# Trust-Region Teacher (信任域)
teacher_logits = mix_coef * current_teacher + (1 - mix_coef) * initial_teacher

# 特点:
1. 教师被限制在初始教师附近
2. 防止教师偏离太远
3. 需要保存初始模型的副本
4. 计算成本更高（需要两个前向传播）

# 选择建议:
- EMA: 更简单，大多数情况效果好
- Trust-Region: 当训练不稳定时可以尝试
- 论文中默认使用 EMA
```

### 5.3 工程实现类

#### Q9: Top-K 近似是如何实现的？为什么需要？

**深挖点**:
```python
# 问题: 全分布 KL 需要存储完整 vocab 大小的 logits
# vocab_size = 150k+ (现代 LLM)
# 存储两个分布需要 2 * 150k * batch_size * seq_len * 4 bytes

# 解决方案: Top-K 近似
K = 100  # 只取 top-100

# 实现步骤:
def topk_distillation(student_logits, teacher_logits, K=100):
    # 1. 获取 student 的 top-K logits
    topk_student_logits, topk_indices = torch.topk(student_logits, K, dim=-1)
    
    # 2. 获取 teacher 对应位置的 logits
    topk_teacher_logits = torch.gather(teacher_logits, dim=-1, index=topk_indices)
    
    # 3. 计算 logsumexp 用于归一化
    student_logsumexp = torch.logsumexp(student_logits, dim=-1, keepdim=True)
    teacher_logsumexp = torch.logsumexp(teacher_logits, dim=-1, keepdim=True)
    
    # 4. 转换为 log-probs
    topk_student_logps = topk_student_logits - student_logsumexp
    topk_teacher_logps = topk_teacher_logits - teacher_logsumexp
    
    # 5. 添加 tail bucket (可选)
    if add_tail:
        # tail = 1 - sum(top_k_probs)
        student_tail = torch.log(1 - torch.exp(topk_student_logps.sum(-1, keepdim=True)))
        teacher_tail = torch.log(1 - torch.exp(topk_teacher_logps.sum(-1, keepdim=True)))
        
        topk_student_logps = torch.cat([topk_student_logps, student_tail], dim=-1)
        topk_teacher_logps = torch.cat([topk_teacher_logps, teacher_tail], dim=-1)
    
    return topk_student_logps, topk_teacher_logps

# 为什么 K=100 是合理的:
# - 自然语言中，下一个 token 的分布通常很集中
# - Top-100 通常覆盖 95%+ 的概率质量
# - 内存从 O(vocab_size) 降到 O(K)
```

#### Q10: 如何处理训练中的 off-policy 问题？

**深挖点**:
```python
# Off-policy 问题来源:
# 1. 生成和训练使用不同精度 (BF16 vs FP32)
# 2. 使用旧 checkpoint 生成的数据训练新模型
# 3. 多轮 mini-batch 更新

# SDPO 的解决方案: Importance Sampling
def compute_self_distillation_loss(..., old_log_probs=None, is_clip=None):
    if is_clip is not None:
        # 计算 IS ratio
        negative_approx_kl = (student_log_probs - old_log_probs).detach()
        negative_approx_kl = torch.clamp(negative_approx_kl, min=-20.0, max=20.0)
        ratio = torch.exp(negative_approx_kl).clamp(max=is_clip)
        
        # 应用 IS 权重
        per_token_loss = per_token_loss * ratio
    
    return loss

# is_clip 的作用:
# - 防止 ratio 过大导致训练不稳定
# - is_clip=2.0 是常用值
# - 相当于对重要性采样进行截断

# Rollout Correction (更高级的处理):
# verl/trainer/config/algorithm.py
class RolloutCorrectionConfig:
    rollout_is: Optional[str] = "token"  # token 或 sequence level
    rollout_is_threshold: float = 2.0    # 截断阈值
```

#### Q11: 分布式训练是如何实现的？

**深挖点**:
```python
# 基于 Ray 的分布式架构
# verl/trainer/ppo/ray_trainer.py

class RayPPOTrainer:
    def __init__(self, config, ...):
        # 1. Resource Pool 管理
        self.resource_pool_manager = ResourcePoolManager(...)
        
        # 2. Worker 类型
        # - Actor: 生成响应 + 策略更新
        # - Critic: 价值估计 (可选)
        # - Ref Policy: 参考策略 (用于 KL 约束)
        # - Reward Model: 奖励计算 (可选)
        
        # 3. Hybrid Engine
        # Actor 和 Rollout 共享 GPU
        # 使用 FSDP 进行训练，vLLM 进行推理
        
    def init_workers(self):
        # 创建 Ray Worker Groups
        # 支持多节点、多 GPU
        # 使用 colocate 优化内存
        
    def fit(self):
        # 训练主循环
        for epoch in range(total_epochs):
            for batch in dataloader:
                # 1. 生成响应
                gen_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                
                # 2. 计算奖励
                reward_tensor, reward_extra = self._compute_or_extract_reward(batch)
                
                # 3. 构建 SDPO 教师输入 (如果启用)
                sdpo_batch = self._maybe_build_self_distillation_batch(batch, reward_tensor)
                
                # 4. 计算 old log probs
                old_log_prob = self._compute_old_log_prob(batch)
                
                # 5. 计算优势
                batch = compute_advantage(batch, adv_estimator)
                
                # 6. 更新 Actor
                actor_output = self._update_actor(batch)
```

### 5.4 实验设计类

#### Q12: SDPO 在哪些任务上效果最好？为什么？

**深挖点**:
```
1. 代码生成 (LiveCodeBench v6):
   - 环境提供丰富的编译/运行时错误
   - SDPO 可以利用这些错误信息定位问题
   - 效果提升最明显

2. 数学推理 (GSM8K, MATH):
   - 可以利用成功案例作为演示
   - 模型可以学习正确的解题步骤
   - 但提升不如代码任务明显

3. 科学问答 (SciKnowEval):
   - 化学、物理、生物等领域
   - 没有丰富环境反馈时，SDPO 也能通过成功案例提升
   - 通过"隐式反馈"实现信用分配

4. 工具使用 (ToolUse):
   - 工具调用的错误信息很有价值
   - SDPO 可以学习何时调用工具、如何处理返回结果

# 关键因素:
- 任务越难，SDPO 提升越明显
- 环境反馈越丰富，SDPO 越有优势
- 成功案例越少，SDPO 的价值越大
```

#### Q13: 如何评估 SDPO 的效果？

**评估指标**:
```python
# 1. 准确率指标
- avg@1: 单次采样的平均准确率
- avg@16: 16 次采样的平均准确率
- pass@k: k 次采样中至少一次正确的概率

# 2. 训练效率
- 达到相同准确率所需的训练时间
- 达到相同准确率所需的采样数量
- 收敛速度

# 3. SDPO 特有指标
- success_group_fraction: 有成功案例的问题比例
- success_sample_fraction: 成功采样的比例
- feedback_used_fraction: 使用反馈的比例
- reprompt_sample_fraction: 使用 reprompt 的比例

# 4. 生成质量
- 响应长度分布
- 多样性指标
- 错误类型分布
```

### 5.5 开放性问题

#### Q14: SDPO 有什么局限性？如何改进？

**标准答案**:
```
局限性:

1. 依赖成功案例:
   - 如果一个问题所有采样都失败，无法提供演示
   - 改进: 可以引入外部知识或人类演示

2. 教师能力上限:
   - 教师和学生是同一模型
   - 如果模型本身能力有限，教师也无法提供更好指导
   - 改进: 可以使用更强的外部模型作为教师

3. 反馈质量:
   - 依赖环境提供的反馈质量
   - 错误或误导性反馈可能有害
   - 改进: 添加反馈过滤或验证机制

4. 计算成本:
   - 需要额外的教师前向传播
   - Top-K 近似可以缓解但不能完全解决
   - 改进: 更高效的近似方法

5. 长序列问题:
   - 超长序列的 KL 散度可能不稳定
   - 改进: 分段计算或使用滑动窗口

可能的改进方向:

1. 多教师集成:
   - 使用多个不同 checkpoint 的教师
   - 或使用不同训练阶段的教师

2. 自适应 alpha:
   - 根据训练阶段动态调整 alpha
   - 早期用 Forward KL 增加探索
   - 后期用 Reverse KL 精细调整

3. 层次化信用分配:
   - 先在 sentence/paragraph 级别分配信用
   - 再在 token 级别细化

4. 与 PRM 结合:
   - 使用 PRM 提供额外的过程监督
   - 结合 SDPO 的自蒸馏信号
```

#### Q15: 如果让你改进 SDPO，你会怎么做？

**回答思路**:
```
1. 分析当前方法的瓶颈
2. 提出具体的改进方案
3. 给出预期效果和验证方法

示例回答:

"我认为 SDPO 在以下几个方面可以改进:

1. **自适应教师正则化**:
   - 当前使用固定的 EMA rate (0.05)
   - 可以根据训练进度动态调整
   - 早期用较大的 rate 快速学习
   - 后期用较小的 rate 稳定训练

2. **分层反馈利用**:
   - 当前将所有反馈同等对待
   - 可以根据反馈的可靠性加权
   - 例如: 编译错误 > 运行时错误 > 警告信息

3. **跨问题知识迁移**:
   - 当前每个问题独立处理
   - 可以利用相似问题的成功案例
   - 构建一个'知识库'存储常见错误模式

4. **与外部工具结合**:
   - 利用静态分析工具提供更精确的反馈
   - 或使用更强的模型生成'伪标签'

验证方法:
- 在标准 benchmark 上对比改进前后的效果
- 分析训练曲线的稳定性
- 进行消融实验验证每个改进的贡献"
```

---

## 6. 系统设计与工程实践

### 6.1 分布式训练架构

```
┌─────────────────────────────────────────────────────────────┐
│                    RayPPOTrainer (Driver)                    │
│  - 训练循环管理                                               │
│  - 数据加载和预处理                                            │
│  - 指标收集和日志                                              │
└─────────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
┌───────────────┐   ┌───────────────┐   ┌───────────────┐
│  Actor Worker │   │  Ref Worker   │   │ Reward Worker │
│  (FSDP/vLLM)  │   │   (FSDP)     │   │   (Rule/RM)   │
│               │   │               │   │               │
│ - 生成响应    │   │ - 计算 ref    │   │ - 计算奖励    │
│ - 计算 logp   │   │   log probs   │   │ - 返回反馈    │
│ - 更新策略    │   │               │   │               │
└───────────────┘   └───────────────┘   └───────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│                    GPU Memory Layout                         │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐          │
│  │   Model     │  │  Optimizer  │  │  Activations│          │
│  │  (BF16)     │  │  States     │  │  (BF16/FP32)│          │
│  └─────────────┘  └─────────────┘  └─────────────┘          │
└─────────────────────────────────────────────────────────────┘
```

### 6.2 内存优化技术

```python
# 1. Gradient Checkpointing
# 用计算换内存，不保存中间激活
model.gradient_checkpointing_enable()

# 2. FSDP (Fully Sharded Data Parallel)
# 将模型参数分片到多个 GPU
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
model = FSDP(model, sharding_strategy=ShardingStrategy.FULL_SHARD)

# 3. Mixed Precision Training
# 使用 BF16 进行前向/反向传播，FP32 进行参数更新
with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
    output = model(input)

# 4. Top-K Distillation
# 只存储 top-K logits，减少内存
topk_logits, topk_indices = torch.topk(logits, k=100)

# 5. Dynamic Batch Size
# 根据序列长度动态调整 batch size
# 避免 padding 浪费
```

### 6.3 训练稳定性技巧

```python
# 1. Gradient Clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# 2. Learning Rate Warmup
scheduler = get_linear_schedule_with_warmup(
    optimizer, 
    num_warmup_steps=10,
    num_training_steps=total_steps
)

# 3. KL Penalty (防止策略偏离太远)
kl_loss = kl_penalty(log_prob, ref_log_prob, kl_penalty="low_var_kl")
loss = pg_loss + kl_coef * kl_loss

# 4. Entropy Bonus (鼓励探索)
entropy = -torch.sum(torch.exp(log_prob) * log_prob, dim=-1)
loss = loss - entropy_coeff * entropy.mean()

# 5. NaN/Inf 检测
if not torch.isfinite(grad_norm):
    optimizer.zero_grad()
    continue
```

### 6.4 数据处理流程

```python
# data/preprocess.py

# 1. 原始数据格式
raw_data = {
    "prompt": "Solve this math problem...",
    "answer": "42",
    "tests": "assert solve() == 42",
    "kind": "math",  # 或 "code"
    "dataset": "gsm8k",
    "elo": 1200,
}

# 2. 转换为训练格式
processed_data = {
    "data_source": "gsm8k",
    "prompt": [{"role": "user", "content": "Solve this math problem..."}],
    "ability": "math",
    "reward_model": {
        "style": "math",
        "ground_truth": "42"
    },
    "extra_info": {
        "split": "train",
        "index": "0",
        "description": "...",
        "problem": "...",
        "elo": 1200,
    }
}

# 3. 存储为 Parquet 格式
# 优化 I/O 性能
```

---

## 7. 相关工作对比分析

### 7.1 RLHF 系列

| 方法 | 核心思想 | 优点 | 缺点 |
|------|----------|------|------|
| **RLHF** | 人类偏好 → RM → PPO | 通用性强 | RM 可能有偏差 |
| **DPO** | 直接从偏好学习策略 | 简单，不需要 RM | 离线方法，可能次优 |
| **KTO** | 只需要好/坏标签 | 数据需求更低 | 信号较弱 |
| **IPO** | 改进 DPO 的过拟合 | 更稳定 | 收益有限 |

### 7.2 RLVR 系列

| 方法 | 核心思想 | 优点 | 缺点 |
|------|----------|------|------|
| **GRPO** | 组内相对奖励 | 简单，不需要 Critic | 信号稀疏 |
| **REINFORCE++** | 带 baseline 的 REINFORCE | 理论基础好 | 方差较大 |
| **RLOO** | Leave-one-out baseline | 更好的基线估计 | 计算成本更高 |
| **SDPO** | 自蒸馏密集信号 | 信用分配好 | 需要成功案例 |

### 7.3 信用分配方法

| 方法 | 核心思想 | 优点 | 缺点 |
|------|----------|------|------|
| **PRM** | 训练过程奖励模型 | 精确 | 标注成本高 |
| **MCTS** | 树搜索 | 探索充分 | 计算成本极高 |
| **SDPO** | 自蒸馏 | 无需额外标注 | 依赖模型能力 |
| **VinePPO** | 多步价值估计 | 理论最优 | 实现复杂 |

### 7.4 知识蒸馏方法

| 方法 | 核心思想 | 与 SDPO 的区别 |
|------|----------|----------------|
| **KD** | 外部教师 → 学生 | SDPO 是自蒸馏 |
| **DistilBERT** | 大模型 → 小模型 | SDPO 不改变模型大小 |
| **BYOL** | 自监督学习 | SDPO 用于 RL |
| **SDPO** | 同一模型自蒸馏 | 利用 in-context learning |

---

## 8. 项目介绍话术模板

### 8.1 一分钟版本

"我参与了 SDPO (Self-Distillation Policy Optimization) 项目，这是 ETH Zurich 提出的一种新的 LLM 后训练方法。核心思想是利用模型自身的 in-context learning 能力解决强化学习中的信用分配问题。

传统 RLHF/RLVR 方法只使用标量奖励，不知道模型具体哪里做错了。SDPO 通过构建'self-teacher'——同一模型在看到反馈后的版本——来提供 token-level 的密集监督信号。

技术上，我们通过 KL 散度让学生分布向教师分布靠拢，并使用 EMA 正则化和 JSD 散度保证训练稳定性。在 LiveCodeBench v6 等基准上，SDPO 相比 GRPO 提升了 5-10% 的准确率。

我的贡献包括 [具体工作，如数据处理、实验调参、代码优化等]。"

### 8.2 详细版本

"让我详细介绍下 SDPO 项目:

**问题背景**:
LLM 后训练中，RLHF 和 RLVR 方法面临严重的信用分配瓶颈。比如代码生成任务，模型写了一段代码，测试失败了，但不知道是哪一行导致的错误。现有方法只能给整个响应一个 0/1 奖励，信号非常稀疏。

**核心洞察**:
我们发现，许多可验证环境实际上提供了丰富的文本反馈，比如编译错误信息、测试失败详情等。更重要的是，LLM 本身具有强大的 in-context learning 能力——如果你给模型展示它的错误和正确答案，它能 retrospectively 识别出自己哪里做错了。

**方法设计**:
基于这个洞察，我们提出了 SDPO。核心是'self-teacher'范式:
1. 学生模型生成多个响应
2. 通过验证器获得反馈（成功案例、错误信息）
3. 构建教师输入：原始问题 + 反馈
4. 教师（同一模型但看到反馈）评估学生响应的质量
5. 通过 KL 散度让学生向教师学习

**技术细节**:
- 使用 stop_grad 防止教师向学生回归
- 使用 EMA 正则化保持教师稳定
- 使用 JSD 散度平衡 Forward/Reverse KL
- 使用 Top-K 近似优化内存

**实验结果**:
在 LiveCodeBench v6、SciKnowEval 等基准上，SDPO 相比 GRPO 有显著提升。特别是在有丰富环境反馈的任务上，提升最为明显。

**我的贡献**:
[具体说明你的工作，例如:]
- 实现了数据预处理流程
- 调优了超参数（alpha, learning rate, batch size）
- 优化了分布式训练的性能
- 进行了消融实验验证各组件的有效性
..."

### 8.3 技术深挖准备

**如果面试官问到具体实现**:

"让我解释下关键的代码实现:

1. **SDPO 损失函数** (`verl/trainer/ppo/core_algos.py:1085`):
   - 接收学生和教师的 log-probs
   - 根据 alpha 参数选择 KL 类型
   - 支持 Top-K 近似
   - 应用 IS 修正处理 off-policy 问题

2. **教师构建** (`verl/trainer/ppo/ray_trainer.py:672`):
   - 从同一 batch 中收集成功案例
   - 提取环境反馈信息
   - 构建 reprompt 模板
   - Tokenize 并拼接学生响应

3. **训练循环** (`verl/trainer/ppo/ray_trainer.py`):
   - 使用 Ray 进行分布式协调
   - Actor Worker 负责生成和训练
   - 支持 FSDP 和 vLLM hybrid engine
   - 自动处理 padding 和序列平衡

4. **配置系统** (`verl/workers/config/actor.py`):
   - 使用 dataclass 定义配置
   - 支持 Hydra 配置覆盖
   - 提供类型检查和验证
..."

---

## 附录: 常见面试问题清单

### A. 基础概念
1. 什么是 RLHF？流程是怎样的？
2. PPO 的核心思想是什么？
3. GRPO 和 PPO 有什么区别？
4. 什么是信用分配问题？
5. 解释 KL 散度的作用

### B. SDPO 算法
1. SDPO 解决什么问题？
2. Self-Teacher 是如何工作的？
3. 为什么需要 stop_grad？
4. Alpha 参数的作用是什么？
5. EMA Teacher 和 Trust-Region Teacher 的区别？

### C. 工程实现
1. Top-K 近似是如何实现的？
2. 如何处理 off-policy 问题？
3. 分布式训练是如何实现的？
4. 内存优化有哪些技巧？
5. 如何保证训练稳定性？

### D. 实验设计
1. SDPO 在哪些任务上效果最好？
2. 如何评估 SDPO 的效果？
3. 有哪些消融实验？
4. 与 baseline 的对比结果如何？

### E. 开放性问题
1. SDPO 有什么局限性？
2. 如何改进 SDPO？
3. 与其他方法相比有什么优势？
4. 未来的研究方向是什么？

---

**祝面试顺利！**
