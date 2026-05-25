# 配置文件说明

## 配置文件结构

本项目使用TOML格式的配置文件，分为两个文件：

1. **config.toml** - 全局配置（数据路径、训练参数等）
2. **{backbone_name}.toml** - 模型配置（backbone特定参数）

## 使用方法

### 方式1：使用默认配置文件

直接运行训练脚本，会自动加载 `configs/config.toml`：

```bash
python train.py
```

### 方式2：指定配置文件

```bash
python train.py --config configs/config.toml
```

### 方式3：命令行参数覆盖配置

命令行参数会覆盖配置文件中的值：

```bash
python train.py --config configs/config.toml --batch_size 64 --learning_rate 0.0005
```

## 可用的Backbone

### LSTM Backbone (`lstmBP`)
使用双层堆叠LSTM模型进行血压预测，适合捕捉长期依赖关系。

### RNN Backbone (`rnnBP`)
使用传统RNN模型进行血压预测，支持tanh和relu两种非线性激活函数，参数量较少。

### Transformer Backbone (`transformerBP`)
使用Transformer编码器模型进行血压预测，通过自注意力机制捕捉序列中的全局依赖关系。

### AEBP Backbone (`aeBP`)
基于AEBP (Accurate and Efficient BP) 架构，使用深度可分离卷积和残差块进行血压预测。

### MyBP Backbone (`myBP`)
基于AEBP架构的变体，使用深度可分离卷积、残差块和通道注意力模块。

### EchoBP Backbone (`echoBP`)
基于AEBP架构，支持使用FFT卷积替换标准卷积（参考FFTNET思路），适合处理长序列信号。

## 添加新的Backbone

要添加新的backbone，只需要：

1. 在 `models/backbone/` 目录下创建新的backbone文件（如 `newBackbone.py`）
2. 实现 `load_config(config: dict, device: Optional[str])` 函数，从配置字典加载模型
3. 在 `configs/` 目录下创建对应的配置文件（如 `newBackbone.toml`）
4. 在 `train.py` 的 `get_model_loader` 函数中添加新backbone的导入：

```python
def get_model_loader(backbone_name: str):
    if backbone_name == 'lstmBP':
        from models.backbone.lstmBP import load_config
        return load_config
    elif backbone_name == 'rnnBP':
        from models.backbone.rnnBP import load_config
        return load_config
    elif backbone_name == 'newBackbone':  # 新增
        from models.backbone.newBackbone import load_config
        return load_config
    else:
        raise ValueError(f"未知的backbone: {backbone_name}")
```

5. 在 `configs/config.toml` 中修改backbone配置：

```toml
[model]
backbone = "newBackbone"
backbone_config = "newBackbone.toml"
```

## 配置文件示例

### config.toml

```toml
[data]
data_path = "D:\\work\\lc\\yu\\data\\wave_data"
output_dir = "./checkpoints"
split_ratio = 0.7
split_mode = "global"
random_seed = 132

[training]
epochs = 100
batch_size = 128
learning_rate = 0.001
num_workers = 0
loss = "mse"  # 损失函数: "mse", "mae", "huber", "smooth_l1"
loss_beta = 1.0  # Huber损失的beta参数（仅对huber/smooth_l1有效），控制从L1到L2的切换点

[model]
backbone = "lstmBP"
backbone_config = "lstmBP.toml"

[device]
device = null  # null表示自动检测

[checkpoint]
resume_from = null
```

### lstmBP.toml

```toml
[model]
input_channels = 10
hidden_size = 256
num_layers = 2
dropout = 0.5
bidirectional = false
fc_hidden_size = 32
```

### rnnBP.toml

```toml
[model]
input_channels = 10
hidden_size = 256
num_layers = 2
dropout = 0.5
bidirectional = false
fc_hidden_size = 32
nonlinearity = "tanh"  # 或 "relu"
```

### transformerBP.toml

```toml
[model]
input_channels = 10
d_model = 256  # 必须是nhead的倍数
nhead = 8
num_layers = 4
dim_feedforward = 1024
dropout = 0.1
fc_hidden_size = 128
activation = "relu"  # 或 "gelu"
```

