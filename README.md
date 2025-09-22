# A-LLM: Semantic-Aware Adaptive Large Language Model

## 项目概述

A-LLM 是一个基于"最省力原则"的自适应大语言模型，通过动态跳过部分 Transformer 层来优化推理效率。项目在 LLaMA 骨干上集成了自适应层跳过机制和复杂度预测器，实现按样本复杂度动态分配计算资源。

### 核心创新
- **自适应层跳过**：基于复杂度预测器动态跳过部分 Transformer 层
- **固定+自适应架构**：前8层固定执行，后8层条件执行
- **最省力原则损失**：训练模型选择能解决问题的最小层数

## 算法原理

### 1. 自适应层跳过架构

#### 固定层 + 自适应层设计
```python
# 伪代码
class ALlamaForCausalLM:
    def __init__(self, num_fixed_layers=8, num_adaptive_layers=8):
        # 前8层：固定执行（总是运行）
        self.fixed_layers = backbone.layers[:num_fixed_layers]
        
        # 后8层：自适应执行（根据复杂度预测器决定是否跳过）
        self.adaptive_layers = backbone.layers[num_fixed_layers:]
        
        # 复杂度预测器：预测每个自适应层的执行计划
        self.predictor = ComplexityPredictor(hidden_dim, num_adaptive_layers)
```

#### 自适应层执行机制
```python
# 伪代码
def forward(self, hidden_states):
    # 1. 固定层：总是执行
    for layer in self.fixed_layers:
        hidden_states = layer(hidden_states)
    
    # 2. 复杂度预测
    execution_plan = self.predictor(hidden_states)  # [batch, num_adaptive_layers]
    
    # 3. 自适应层：条件执行
    for i, layer in enumerate(self.adaptive_layers):
        gate = execution_plan[:, i]  # [batch]
        
        # 计算层输出
        layer_output = layer(hidden_states)
        
        # 残差连接 + 门控
        hidden_states = hidden_states + gate.unsqueeze(-1).unsqueeze(-1) * layer_output
    
    return hidden_states
```

### 2. 最省力原则训练

#### 训练算法
```python
# 伪代码
for batch in dataloader:
    # 1. 为每个样本找到最小可行计算量
    k_min = find_cheapest_correct_config(model, batch)
    
    # 2. 自适应前向传播
    logits, execution_plan = model(input_ids, attention_mask)
    
    # 3. 计算损失
    L_task = CrossEntropyLoss(logits, labels)
    L_effort = L1Loss(execution_plan.sum(dim=1), k_min)
    total_loss = L_task + λ * L_effort
    
    # 4. 反向传播
    total_loss.backward()
    optimizer.step()
```

#### 复杂度预测器
```python
# 伪代码
class ComplexityPredictor(nn.Module):
    def forward(self, hidden_states):
        # 序列维度平均池化
        pooled = hidden_states.mean(dim=1)
        
        # 两层MLP预测执行计划
        logits = self.mlp(pooled)  # [batch, num_adaptive_layers]
        
        # 训练时：Gumbel-Softmax采样
        if training:
            probs = sigmoid(logits)
            hard = bernoulli(probs)
            return hard + probs - probs.detach()  # 直通估计器
        else:
            return (sigmoid(logits) > 0.5).float()
```

## 环境准备

### 系统要求
- Python 3.10+
- CUDA 11.8/12.x
- NVIDIA GPU（显存 ≥ 16GB 推荐）
- 多GPU支持（可选）

### 安装依赖
```bash
pip install -r requirements.txt
```

> **注意**：本项目使用 4-bit 量化（bitsandbytes）。Windows 用户建议使用 WSL2 或 Linux 环境。

## 数据准备

### 1. 模型权重下载

#### 推荐模型（需要HF权限）
```bash
# 安装HF CLI
pip install -U "huggingface_hub[cli]"
huggingface-cli login

# 下载 LLaMA 3.1 8B
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct \
  --local-dir /path/to/llama3-8b \
  --local-dir-use-symlinks False
```

#### 测试用轻量模型
```bash
# TinyLlama（无需权限）
huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --local-dir /path/to/tinyllama \
  --local-dir-use-symlinks False
```

### 2. 数据集配置
项目自动下载并处理 GSM8K 数据集：
- 训练集：7,473 个数学推理样本
- 测试集：1,319 个样本
- 自动复杂度标注：基于答案中的计算步骤数

## 实验流程

### 1. 快速验证（Smoke Test）

#### 配置小规模实验
```python
# 在 train.py 中修改参数
model_name = "/path/to/tinyllama"  # 使用轻量模型
batch_size = 2
num_epochs = 1
eval_every = 999999  # 减少评估频率
```

#### 启用小数据集（可选）
```python
# 在 data_loader.py 中取消注释
ds = raw_ds[split].shuffle(seed=42).select(range(max(32, int(0.01 * len(raw_ds[split])))))
```

#### 运行验证
```bash
python -m a_llm_project.train
```

### 2. 完整训练实验

#### 配置完整实验
```python
# 在 train.py 中修改参数
model_name = "/path/to/llama3-8b"  # 使用完整模型
batch_size = 4  # 单GPU
# batch_size = 8  # 双GPU（自动检测）
num_epochs = 3
eval_every = 100
save_every = 500
```

#### 运行完整训练
```bash
python -m a_llm_project.train
```

### 3. 实验输出

训练过程会生成以下文件：
```
experiments/a_llm_gsm8k_YYYYMMDD_HHMMSS/
├── config.json              # 实验配置
├── training.log             # 训练日志
├── training_stats.json      # 训练统计
├── best_model.pt            # 最佳模型
├── checkpoint_step_*.pt     # 检查点
└── final_model_epoch_*.pt   # 各轮次最终模型
```

## 评估指标

### 1. 固定层配置评估
- **2层配置**：使用前8个固定层 + 2个自适应层（总共10层）
- **4层配置**：使用前8个固定层 + 4个自适应层（总共12层）
- **6层配置**：使用前8个固定层 + 6个自适应层（总共14层）
- **8层配置**：使用前8个固定层 + 8个自适应层（总共16层，全量）

### 2. 自适应模式评估
- **准确率**：模型自选层数配置下的任务准确率
- **平均层数**：实际使用的平均自适应层数
- **效率提升**：相比固定8层配置的计算效率提升

### 3. 复杂度预测评估
- **预测准确率**：复杂度预测器选择正确层数配置的比例
- **层数节省**：相比最高配置节省的层数
- **最省力损失**：L_effort 损失值（越小越好）

## 实验结果分析

### 预期结果
1. **自适应模式**应达到与8层配置相近的准确率
2. **平均层数**应显著低于8层配置
3. **复杂度预测器**应学会为简单问题选择较少的自适应层

### 关键指标
- `adaptive_acc`：自适应模式准确率
- `adaptive_avg_layers`：平均使用的自适应层数
- `L_effort`：最省力损失（越小越好）
- `k_min_avg`：平均最小可行层数
- `fixed_k=2/4/6/8`：各固定层配置的准确率

## 故障排除

### 常见问题

1. **显存不足**
   - 减小 `batch_size`
   - 使用更小的模型（如 TinyLlama）
   - 启用梯度累积

2. **bitsandbytes 错误**
   - 使用 WSL2 或 Linux 环境
   - 检查 CUDA 版本兼容性

3. **设备不匹配**
   - 确保所有张量在同一设备上
   - 检查模型加载路径

4. **数据加载错误**
   - 检查网络连接
   - 使用本地数据集缓存

### 性能优化

1. **多GPU 训练**
   - 自动检测可用GPU
   - 动态调整批次大小
   - 避免 DataParallel 与量化模型的兼容性问题

2. **内存优化**
   - 使用 4-bit 量化
   - LoRA 微调减少可训练参数
   - 梯度检查点（可选）

## 项目结构

```
a_llm_project/
├── __init__.py              # 包初始化
├── model.py                 # A-LLM 模型定义
├── data_loader.py           # 数据加载和预处理
├── train.py                 # 训练脚本
├── elastic_layers.py        # 弹性计算层实现
├── requirements.txt         # 依赖列表
└── README.md               # 项目文档
```

## 引用

如果您使用了本项目，请引用：

```bibtex
@misc{a-llm-2024,
  title={A-LLM: Semantic-Aware Adaptive Large Language Model},
  author={Your Name},
  year={2024},
  howpublished={GitHub Repository},
  url={https://github.com/your-repo/a-llm-project}
}
```

## 许可证

本项目采用 MIT 许可证。详见 LICENSE 文件。

