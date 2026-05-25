"""
ResNet 2D模型，用于从PPG时序信号预测血压（SBP和DBP）
输入: (batch, 480, 800) 的PPG时序信号，当作单通道图像 (batch, 1, 480, 800) 处理
输出: SBP和DBP两个血压预测值
支持 ResNet18 和 ResNet50，通过配置 layers 参数选择
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
import torchvision.models as models


class DifferentialFusionChannelSelection1D(nn.Module):
    """
    双流差分压缩通道选择模块（1D版本）
    
    将原始信号和差分信号分别提取特征后融合，高效保留变化率信息
    """
    
    def __init__(
        self,
        input_channels: int,
        output_channels: int
    ):
        """
        初始化双流差分压缩模块
        
        Args:
            input_channels: 输入通道数
            output_channels: 输出通道数（必须是偶数）
        """
        super(DifferentialFusionChannelSelection1D, self).__init__()
        
        # 确保output_channels是偶数，以便平均分配
        assert output_channels % 2 == 0, f"output_channels ({output_channels}) 必须是偶数，以便分配给原始信号和差分信号各一半"
        
        half_channels = output_channels // 2
        
        # 原始信号分支：input_channels -> output_channels/2
        self.raw_conv = nn.Sequential(
            nn.Conv1d(
                input_channels,
                half_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False
            ),
            nn.BatchNorm1d(half_channels),
            nn.ReLU(inplace=True)
        )
        
        # 差分信号分支：input_channels -> output_channels/2
        self.diff_conv = nn.Sequential(
            nn.Conv1d(
                input_channels,
                half_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False
            ),
            nn.BatchNorm1d(half_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, input_channels, length)
        
        Returns:
            输出张量，形状为 (batch, output_channels, length)
        """
        # 1. 计算一阶差分
        # torch.diff 计算相邻元素的差值，输出长度会减1
        # 使用 prepend 参数在开头添加第一个元素，保持长度一致
        diff = torch.diff(x, dim=-1, prepend=x[..., 0:1])  # (batch, input_channels, length)
        
        # 2. 分别提取原始信号和差分信号的特征
        x_raw_feat = self.raw_conv(x)      # (batch, output_channels/2, length)
        x_diff_feat = self.diff_conv(diff)  # (batch, output_channels/2, length)
        
        # 3. 拼接融合
        x_fused = torch.cat([x_raw_feat, x_diff_feat], dim=1)  # (batch, output_channels, length)
        
        return x_fused


class ResNet2DBloodPressure(nn.Module):
    """
    ResNet 2D模型，用于血压预测
    
    架构：
    - 将输入 (B, 480, 800) 转换为 (B, 1, 480, 800) 作为单通道图像
    - ResNet骨干网络（2D卷积，支持ResNet18或ResNet50）
    - 全局平均池化
    - 两个独立的MLP分别输出SBP和DBP
    
    通过 layers 参数选择模型：
    - layers = [2, 2, 2, 2] -> ResNet18 (BasicBlock)
    - layers = [3, 4, 6, 3] -> ResNet50 (Bottleneck)
    """
    
    def __init__(
        self,
        input_channels: int = 480,
        input_height: int = 480,
        input_width: int = 800,
        dropout: float = 0.5,
        fc_hidden_size: int = 512,
        pretrained: bool = False,
        layers: list = [2, 2, 2, 2],
        use_differential_fusion: bool = False,
        differential_fusion_channels: int = 256
    ):
        """
        初始化模型
        
        Args:
            input_channels: 输入通道数（实际会被转换为1通道）
            input_height: 输入高度（480）
            input_width: 输入宽度（800）
            dropout: Dropout概率
            fc_hidden_size: 全连接层隐藏层大小
            pretrained: 是否使用预训练的ResNet权重
            layers: 每个阶段的块数量列表，例如 [2, 2, 2, 2] 表示ResNet18，[3, 4, 6, 3] 表示ResNet50
            use_differential_fusion: 是否使用双流差分压缩（True）或直接输入（False）
            differential_fusion_channels: 双流差分压缩的输出通道数（默认256）
        """
        super(ResNet2DBloodPressure, self).__init__()
        
        self.input_channels = input_channels
        self.input_height = input_height
        self.input_width = input_width
        self.dropout = dropout
        self.fc_hidden_size = fc_hidden_size
        self.layers = layers
        self.use_differential_fusion = use_differential_fusion
        self.differential_fusion_channels = differential_fusion_channels
        
        # 双流差分压缩通道选择（如果启用）
        if use_differential_fusion:
            self.differential_fusion = DifferentialFusionChannelSelection1D(
                input_channels=input_channels,
                output_channels=differential_fusion_channels
            )
            # 输入转换层的输入通道数改为differential_fusion_channels
            input_conv_input_channels = differential_fusion_channels
        else:
            self.differential_fusion = nn.Identity()
            input_conv_input_channels = input_channels
        
        # 根据 layers 配置判断使用哪种 ResNet
        # ResNet18: [2, 2, 2, 2] -> 使用 resnet18
        # ResNet50: [3, 4, 6, 3] -> 使用 resnet50
        if layers == [2, 2, 2, 2]:
            self.resnet_version = 18
            resnet_model = models.resnet18(pretrained=pretrained)
        elif layers == [3, 4, 6, 3]:
            self.resnet_version = 50
            resnet_model = models.resnet50(pretrained=pretrained)
        else:
            raise ValueError(f"不支持的 layers 配置: {layers}. 支持: [2, 2, 2, 2] (ResNet18) 或 [3, 4, 6, 3] (ResNet50)")
        
        # 输入通道转换层：将 (B, channels, 800) 转换为 (B, 1, 480, 800)
        # 输入是 (batch, channels, 800)，需要先转换为 (batch, channels, 1, 800)，然后通过1x1卷积压缩为单通道
        # 使用1x1卷积将多通道压缩为单通道
        self.input_conv = nn.Conv2d(
            input_conv_input_channels,
            1,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )
        self.input_bn = nn.BatchNorm2d(1)
        self.input_relu = nn.ReLU(inplace=True)
        
        # 加载ResNet骨干网络（去掉最后的全连接层）
        # 修改第一层卷积，使其接受1通道输入（而不是3通道）
        # 原始ResNet的第一层是: Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        # 我们改为: Conv2d(1, 64, kernel_size=7, stride=2, padding=3)
        self.backbone = nn.Sequential(*list(resnet_model.children())[:-2])
        
        # 替换第一层卷积以接受1通道输入
        original_first_conv = self.backbone[0]
        self.backbone[0] = nn.Conv2d(
            1,  # 输入通道改为1
            original_first_conv.out_channels,
            kernel_size=original_first_conv.kernel_size,
            stride=original_first_conv.stride,
            padding=original_first_conv.padding,
            bias=original_first_conv.bias is not None
        )
        
        # 如果使用预训练权重，尝试初始化第一层
        if pretrained:
            # 将预训练的3通道权重平均后作为1通道权重
            with torch.no_grad():
                pretrained_weight = original_first_conv.weight.data
                # 对3个通道求平均，得到1个通道的权重
                self.backbone[0].weight.data = pretrained_weight.mean(dim=1, keepdim=True)
                if original_first_conv.bias is not None:
                    self.backbone[0].bias.data = original_first_conv.bias.data
        
        # 计算ResNet输出的特征维度
        # ResNet18的输出是 (batch, 512, H', W')
        # ResNet50的输出是 (batch, 2048, H', W')
        # 我们需要计算经过ResNet后的空间维度
        # 注意：输入是 (1, channels, 800)，经过differential_fusion和input_conv后是 (1, 1, 480, 800)
        with torch.no_grad():
            dummy_input = torch.zeros(1, input_channels, input_width)  # (1, 480, 800)
            dummy_input = self.differential_fusion(dummy_input)  # (1, differential_fusion_channels, 800) 或 (1, input_channels, 800)
            dummy_input = dummy_input.unsqueeze(2)  # (1, channels, 1, 800)
            dummy_input = self.input_conv(dummy_input)  # (1, 1, 480, 800)
            dummy_output = self.backbone(dummy_input)
            self.feature_dim = dummy_output.size(1)  # ResNet18: 512, ResNet50: 2048
            self.feature_height = dummy_output.size(2)
            self.feature_width = dummy_output.size(3)
        
        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        # Dropout层
        self.dropout_layer = nn.Dropout(dropout)
        
        # 全连接层 - SBP预测
        self.fc_sbp = nn.Sequential(
            nn.Linear(self.feature_dim, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden_size, 1)  # 输出单个SBP值
        )
        
        # 全连接层 - DBP预测
        self.fc_dbp = nn.Sequential(
            nn.Linear(self.feature_dim, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden_size, 1)  # 输出单个DBP值
        )
        
        # 权重初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        初始化模型权重
        """
        # 初始化输入转换层
        for m in [self.input_conv, self.input_bn]:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        # 初始化全连接层
        for m in [self.fc_sbp, self.fc_dbp]:
            for layer in m:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, 0, 0.01)
                    if layer.bias is not None:
                        nn.init.constant_(layer.bias, 0)
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码器：提取全连接层之前的特征（包含全局平均池化）
        
        Args:
            x: 输入张量，形状为 (batch, 480, 800) - 480是通道数，800是时间长度
        
        Returns:
            features: 特征张量，形状为 (batch, feature_dim) - 已进行全局平均池化
        """
        # 双流差分压缩（如果启用）
        x = self.differential_fusion(x)  # (batch, differential_fusion_channels, 800) 或 (batch, input_channels, 800)
        
        # 输入是 (batch, channels, 800)，需要转换为 (batch, 1, 480, 800) 作为单通道图像
        # 首先将 (batch, channels, 800) 转换为 (batch, channels, 1, 800)，然后通过1x1卷积压缩为单通道
        if x.dim() == 3:
            # (batch, channels, 800) -> (batch, channels, 1, 800) -> 通过卷积 -> (batch, 1, 480, 800)
            x = x.unsqueeze(2)  # (batch, channels, 1, 800)
            # 使用1x1卷积将channels压缩为1通道
            x = self.input_conv(x)  # (batch, 1, 480, 800)
            x = self.input_bn(x)
            x = self.input_relu(x)
        elif x.dim() == 4:
            # 如果已经是4D，检查是否需要转换
            if x.size(1) != 1:
                # 使用1x1卷积将多通道压缩为单通道
                x = self.input_conv(x)
                x = self.input_bn(x)
                x = self.input_relu(x)
        else:
            raise ValueError(f"输入维度不正确: {x.dim()}, 期望3D (batch, channels, length) 或 4D (batch, channels, height, width)")
        
        # ResNet骨干网络
        x = self.backbone(x)  # ResNet18: (batch, 512, H', W'), ResNet50: (batch, 2048, H', W')
        
        # 全局平均池化
        x = self.avgpool(x)  # ResNet18: (batch, 512, 1, 1), ResNet50: (batch, 2048, 1, 1)
        x = x.view(x.size(0), -1)  # ResNet18: (batch, 512), ResNet50: (batch, 2048)
        
        return x
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, 480, 800) 或 (batch, channels, height, width)
        
        Returns:
            sbp: 收缩压预测值，形状为 (batch, 1)
            dbp: 舒张压预测值，形状为 (batch, 1)
        """
        # 使用encode方法提取特征（已经包含全局平均池化）
        x = self.encode(x)  # (batch, feature_dim)
        
        # Dropout
        x = self.dropout_layer(x)
        
        # 通过两个全连接层分别预测SBP和DBP
        # FC层直接输出归一化的值（例如1.2表示120mmHg），计算误差时需要乘以100恢复真实值
        sbp = self.fc_sbp(x)  # (batch, 1) 输出归一化值，如1.2表示120mmHg
        dbp = self.fc_dbp(x)  # (batch, 1) 输出归一化值，如0.8表示80mmHg
        
        return sbp, dbp
    
    def get_post_encode_parameters(self):
        """
        获取encoder之后需要训练的参数（包括dropout、FC层等）
        
        Returns:
            参数迭代器，包含所有encoder之后需要训练的参数
        """
        post_encode_params = []
        # Dropout层（通常没有参数，但为了完整性包含）
        if hasattr(self, 'dropout_layer') and hasattr(self.dropout_layer, 'parameters'):
            post_encode_params.extend(self.dropout_layer.parameters())
        # FC层
        if hasattr(self, 'fc_sbp'):
            post_encode_params.extend(self.fc_sbp.parameters())
        if hasattr(self, 'fc_dbp'):
            post_encode_params.extend(self.fc_dbp.parameters())
        
        return post_encode_params
    
    def get_model_info(self) -> dict:
        """
        获取模型信息
        
        Returns:
            包含模型参数的字典
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'input_channels': self.input_channels,
            'input_height': self.input_height,
            'input_width': self.input_width,
            'dropout': self.dropout,
            'fc_hidden_size': self.fc_hidden_size,
            'feature_dim': self.feature_dim,
            'feature_height': self.feature_height,
            'feature_width': self.feature_width,
            'resnet_version': self.resnet_version,
            'layers': self.layers,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params
        }


def get_device(device: Optional[str] = None) -> torch.device:
    """
    获取计算设备（CPU或CUDA）
    
    Args:
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        torch.device对象
    """
    if device is None:
        # 自动检测：如果有CUDA可用则使用CUDA，否则使用CPU
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    elif device == 'cuda' and not torch.cuda.is_available():
        print("警告: CUDA不可用，将使用CPU")
        device = 'cpu'
    
    return torch.device(device)


def create_model(
    input_channels: int = 480,
    input_height: int = 480,
    input_width: int = 800,
    dropout: float = 0.5,
    fc_hidden_size: int = 512,
    pretrained: bool = False,
    layers: list = [2, 2, 2, 2],
    use_differential_fusion: bool = False,
    differential_fusion_channels: int = 256,
    device: Optional[str] = None
) -> ResNet2DBloodPressure:
    """
    创建模型的便捷函数
    
    Args:
        input_channels: 输入通道数（480）
        input_height: 输入高度（480）
        input_width: 输入宽度（800）
        dropout: Dropout概率
        fc_hidden_size: 全连接层隐藏层大小
        pretrained: 是否使用预训练的ResNet权重
        layers: 每个阶段的块数量列表，例如 [2, 2, 2, 2] 表示ResNet18，[3, 4, 6, 3] 表示ResNet50
        use_differential_fusion: 是否使用双流差分压缩（True）或直接输入（False）
        differential_fusion_channels: 双流差分压缩的输出通道数（默认256）
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    model = ResNet2DBloodPressure(
        input_channels=input_channels,
        input_height=input_height,
        input_width=input_width,
        dropout=dropout,
        fc_hidden_size=fc_hidden_size,
        pretrained=pretrained,
        layers=layers,
        use_differential_fusion=use_differential_fusion,
        differential_fusion_channels=differential_fusion_channels
    )
    
    # 将模型移动到指定设备
    device_obj = get_device(device)
    model = model.to(device_obj)
    
    return model


def load_config(config: dict, device: Optional[str] = None) -> ResNet2DBloodPressure:
    """
    从配置字典加载模型
    
    Args:
        config: 配置字典，应包含以下键：
            - input_channels: 输入通道数（可选，默认为480）
            - input_height: 输入高度（可选，默认为480）
            - input_width: 输入宽度（可选，默认为800）
            - dropout: Dropout概率
            - fc_hidden_size: 全连接层隐藏层大小
            - pretrained: 是否使用预训练的ResNet权重（可选，默认为False）
            - layers: 每个阶段的块数量列表（可选，默认为[2, 2, 2, 2]表示ResNet18）
                - [2, 2, 2, 2] -> ResNet18
                - [3, 4, 6, 3] -> ResNet50
            - use_differential_fusion: 是否使用双流差分压缩（可选，默认为False）
            - differential_fusion_channels: 双流差分压缩的输出通道数（可选，默认为256）
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    return create_model(
        input_channels=config.get('input_channels', 480),
        input_height=config.get('input_height', 480),
        input_width=config.get('input_width', 800),
        dropout=config['dropout'],
        fc_hidden_size=config['fc_hidden_size'],
        pretrained=config.get('pretrained', False),
        layers=config.get('layers', [2, 2, 2, 2]),
        use_differential_fusion=config.get('use_differential_fusion', False),
        differential_fusion_channels=config.get('differential_fusion_channels', 256),
        device=device
    )


if __name__ == '__main__':
    # 测试模型
    print("=" * 60)
    print("测试ResNet 2D血压预测模型")
    print("=" * 60)
    
    # 设备设置（None表示自动检测，也可以手动指定 'cpu' 或 'cuda'）
    device = None  # 自动检测设备
    
    device_obj = get_device(device)
    print(f"\n使用设备: {device_obj}")
    if device_obj.type == 'cuda':
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")
        print(f"CUDA版本: {torch.version.cuda}")
    
    batch_size = 32
    channels = 480
    height = 480
    width = 800
    
    # 创建模型（会自动移动到指定设备）
    # 测试 ResNet18
    print("\n测试 ResNet18 (layers=[2, 2, 2, 2])")
    model = create_model(
        input_channels=channels,
        input_height=height,
        input_width=width,
        dropout=0.5,
        fc_hidden_size=512,
        pretrained=False,
        layers=[2, 2, 2, 2],
        device=device
    )
    
    # 创建随机输入: (batch, 480, 800)
    # 注意：输入是 (batch, channels, length)，即 (batch, 480, 800)
    x = torch.randn(batch_size, channels, width, device=device_obj)
    print(f"\n输入形状: {x.shape} (batch, channels, length)")
    
    # 前向传播
    model.eval()
    with torch.no_grad():
        sbp, dbp = model(x)
    
    print(f"SBP输出形状: {sbp.shape}")
    print(f"DBP输出形状: {dbp.shape}")
    
    # 打印模型信息
    model_info = model.get_model_info()
    print(f"\n模型参数数量: {model_info['total_parameters']:,}")
    print(f"\n模型配置:")
    print(f"  - 输入通道数: {model_info['input_channels']}")
    print(f"  - 输入高度: {model_info['input_height']}")
    print(f"  - 输入宽度: {model_info['input_width']}")
    print(f"  - ResNet版本: ResNet{model_info['resnet_version']}")
    print(f"  - Layers配置: {model_info['layers']}")
    print(f"  - 特征维度: {model_info['feature_dim']}")
    print(f"  - 特征图尺寸: {model_info['feature_height']} x {model_info['feature_width']}")
    print(f"  - Dropout: {model_info['dropout']}")
    print(f"  - FC隐藏层大小: {model_info['fc_hidden_size']}")
    
    # 测试 ResNet50
    print("\n" + "=" * 60)
    print("测试 ResNet50 (layers=[3, 4, 6, 3])")
    print("=" * 60)
    model50 = create_model(
        input_channels=channels,
        input_height=height,
        input_width=width,
        dropout=0.5,
        fc_hidden_size=512,
        pretrained=False,
        layers=[3, 4, 6, 3],
        device=device
    )
    
    model50.eval()
    with torch.no_grad():
        sbp50, dbp50 = model50(x)
    
    print(f"SBP输出形状: {sbp50.shape}")
    print(f"DBP输出形状: {dbp50.shape}")
    
    model50_info = model50.get_model_info()
    print(f"\n模型参数数量: {model50_info['total_parameters']:,}")
    print(f"  - ResNet版本: ResNet{model50_info['resnet_version']}")
    print(f"  - Layers配置: {model50_info['layers']}")
    print(f"  - 特征维度: {model50_info['feature_dim']}")