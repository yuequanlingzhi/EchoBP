"""
Vision Transformer (ViT) 模型，用于从PPG时序信号预测血压（SBP和DBP）
输入: (batch, 480, 800) 的PPG时序信号
处理流程:
1. 使用differential_fusion将480通道压缩为256通道，保持800长度 -> (batch, 256, 800)
2. 转换为图像格式并缩放到(256, 256) -> (batch, 1, 256, 256)
3. 输入ViT进行特征提取
输出: SBP和DBP两个血压预测值
支持不同的 ViT 配置，通过配置选择模型大小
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


class ViTBloodPressure(nn.Module):
    """
    Vision Transformer模型，用于血压预测
    
    架构：
    1. 可选的differential_fusion通道选择：(B, 480, 800) -> (B, 256, 800)
    2. 转换为图像格式：(B, 256, 800) -> (B, 1, 256, 800)
    3. 直接输入ViT（不缩放）：(B, 1, 256, 800) -> ViT处理
    4. ViT骨干网络（Vision Transformer，支持非正方形输入）
    5. 使用CLS token得到特征
    6. 两个独立的MLP分别输出SBP和DBP
    
    支持不同的ViT配置：
    - image_size: 图像尺寸，需要适配输入尺寸
    - patch_size: patch大小
    - num_layers: Transformer层数
    - hidden_dim: 隐藏层维度
    - mlp_dim: MLP维度
    - num_heads: 注意力头数
    - use_initial_channel_selection: 是否使用differential_fusion进行通道选择
    - initial_channel_selection_channels: differential_fusion后的通道数
    """
    
    def __init__(
        self,
        input_channels: int = 480,
        input_height: int = 480,
        input_width: int = 800,
        dropout: float = 0.5,
        fc_hidden_size: int = 512,
        pretrained: bool = False,
        image_size: int = 224,
        patch_size: int = 16,
        num_layers: int = 12,
        hidden_dim: int = 768,
        mlp_dim: int = 3072,
        num_heads: int = 12,
        use_initial_channel_selection: bool = False,
        initial_channel_selection_method: str = "differential_fusion",
        initial_channel_selection_channels: int = 256
    ):
        """
        初始化模型
        
        Args:
            input_channels: 输入通道数（480）
            input_height: 输入高度（480）
            input_width: 输入宽度（800）
            dropout: Dropout概率
            fc_hidden_size: 全连接层隐藏层大小
            pretrained: 是否使用预训练的ViT权重
            image_size: ViT期望的图像尺寸（需要调整输入尺寸或使用自适应）
            patch_size: patch大小
            num_layers: Transformer层数
            hidden_dim: 隐藏层维度
            mlp_dim: MLP维度
            num_heads: 注意力头数
            use_initial_channel_selection: 是否使用初始通道选择（differential_fusion）
            initial_channel_selection_method: 通道选择方法（目前只支持"differential_fusion"）
            initial_channel_selection_channels: 通道选择输出通道数（differential_fusion后的通道数）
        """
        super(ViTBloodPressure, self).__init__()
        
        self.input_channels = input_channels
        self.input_height = input_height
        self.input_width = input_width
        self.dropout = dropout
        self.fc_hidden_size = fc_hidden_size
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.mlp_dim = mlp_dim
        self.num_heads = num_heads
        self.use_initial_channel_selection = use_initial_channel_selection
        self.initial_channel_selection_method = initial_channel_selection_method
        self.initial_channel_selection_channels = initial_channel_selection_channels
        
        # 可选的初始通道选择模块：使用differential_fusion将input_channels压缩到initial_channel_selection_channels
        if use_initial_channel_selection:
            if initial_channel_selection_method == "differential_fusion":
                self.initial_channel_selection = DifferentialFusionChannelSelection1D(
                    input_channels=input_channels,
                    output_channels=initial_channel_selection_channels
                )
                # 经过differential_fusion后，通道数变为initial_channel_selection_channels
                channel_after_selection = initial_channel_selection_channels
            else:
                raise ValueError(f"不支持的通道选择方法: {initial_channel_selection_method}")
        else:
            self.initial_channel_selection = nn.Identity()
            channel_after_selection = input_channels
        
        # 输入通道转换层：将 (B, channel_after_selection, 800) 转换为 (B, 1, H, W) 的单通道图像
        # 输入是 (batch, channel_after_selection, 800)，需要先转换为 (batch, channel_after_selection, 1, 800)，然后通过1x1卷积压缩为单通道
        self.input_conv = nn.Conv2d(
            channel_after_selection,
            1,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )
        self.input_bn = nn.BatchNorm2d(1)
        self.input_relu = nn.ReLU(inplace=True)
        
        # 不进行尺寸缩放，直接使用differential_fusion后的尺寸
        # 如果使用differential_fusion，输入尺寸为 (initial_channel_selection_channels, input_width)
        # 例如: (256, 800)
        if use_initial_channel_selection:
            # 使用differential_fusion后的尺寸
            self.actual_height = initial_channel_selection_channels  # 256
            self.actual_width = input_width  # 800
        else:
            # 不使用differential_fusion，使用原始尺寸
            self.actual_height = input_height  # 480
            self.actual_width = input_width  # 800
        
        # 不进行尺寸适配，直接使用实际尺寸
        self.size_adapter = nn.Identity()
        
        # 构建ViT骨干网络
        # 计算patch数量（支持非正方形输入）
        # 实际输入尺寸为 (actual_height, actual_width)，例如 (256, 800)
        num_patches_h = self.actual_height // patch_size
        num_patches_w = self.actual_width // patch_size
        num_patches = num_patches_h * num_patches_w
        
        # Patch embedding: 将图像分割成patches并投影到embedding维度
        self.patch_embed = nn.Conv2d(
            1,  # 输入通道为1（单通道图像）
            hidden_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False
        )
        
        # CLS token（用于分类任务）
        self.class_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        # 位置编码（可学习的）
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, hidden_dim))
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-norm架构
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Layer norm（用于最终输出）
        self.encoder_norm = nn.LayerNorm(hidden_dim)
        
        # 特征维度
        self.feature_dim = hidden_dim
        
        # 如果使用预训练权重，尝试加载（需要适配）
        if pretrained:
            self._load_pretrained_weights()
        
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
    
    def _load_pretrained_weights(self):
        """尝试加载预训练权重（如果可用）"""
        try:
            # 尝试加载torchvision的ViT预训练权重
            vit_model = models.vit_b_16(pretrained=True)
            
            # 适配patch embedding权重（从3通道改为1通道）
            with torch.no_grad():
                pretrained_weight = vit_model.conv_proj.weight.data
                # 对3个通道求平均，得到1个通道的权重
                self.patch_embed.weight.data = pretrained_weight.mean(dim=1, keepdim=True)
            
            # 适配位置编码（如果尺寸匹配）
            if self.pos_embed.shape == vit_model.pos_embed.shape:
                self.pos_embed.data = vit_model.pos_embed.data
            
            # 适配CLS token
            if self.class_token.shape == vit_model.class_token.shape:
                self.class_token.data = vit_model.class_token.data
            
            # 适配Transformer编码器权重（如果层数匹配）
            if len(self.transformer.layers) == len(vit_model.encoder.layers):
                for our_layer, pretrained_layer in zip(self.transformer.layers, vit_model.encoder.layers):
                    our_layer.load_state_dict(pretrained_layer.state_dict(), strict=False)
            
            # 适配Layer norm
            if hasattr(vit_model.encoder, 'ln'):
                self.encoder_norm.load_state_dict(vit_model.encoder.ln.state_dict())
            
            print("成功加载ViT预训练权重（部分适配）")
        except Exception as e:
            print(f"无法加载预训练权重: {e}，将使用随机初始化")
    
    def _initialize_weights(self):
        """
        初始化模型权重
        """
        # 初始化differential_fusion模块（如果使用）
        if self.use_initial_channel_selection and isinstance(self.initial_channel_selection, DifferentialFusionChannelSelection1D):
            for m in [self.initial_channel_selection.raw_conv, self.initial_channel_selection.diff_conv]:
                for layer in m:
                    if isinstance(layer, nn.Conv1d):
                        nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
                    elif isinstance(layer, nn.BatchNorm1d):
                        nn.init.constant_(layer.weight, 1)
                        nn.init.constant_(layer.bias, 0)
        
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
        编码器：提取全连接层之前的特征
        
        Args:
            x: 输入张量，形状为 (batch, 480, 800) - 480是通道数，800是时间长度
        
        Returns:
            features: 特征张量，形状为 (batch, feature_dim)
        """
        # 步骤1: 可选的初始通道选择（differential_fusion）
        # (batch, 480, 800) -> (batch, 256, 800)
        x = self.initial_channel_selection(x)  # (batch, initial_channel_selection_channels, 800) 或 (batch, input_channels, 800)
        
        # 步骤2: 转换为图像格式
        # (batch, channels, 800) -> (batch, 1, channels, 800)
        # 注意：channels作为高度维度，800作为宽度维度
        # 直接reshape，不使用卷积融合通道（保持每个通道的信息）
        if x.dim() == 3:
            # (batch, channels, 800) -> (batch, 1, channels, 800)
            # 在通道维度前插入新维度，channels作为高度，800作为宽度
            x = x.unsqueeze(1)  # (batch, 1, channels, 800)
            # 现在x的格式是 (batch, 1, 256, 800)，其中1是通道数，256是高度，800是宽度
            # 这正是ViT需要的格式，不需要额外的卷积
        elif x.dim() == 4:
            # 如果已经是4D，检查格式
            # 期望格式: (batch, 1, height, width)
            if x.size(1) != 1:
                # 如果是 (batch, channels, height, width)，需要通过卷积压缩为1通道
                x = self.input_conv(x)
                x = self.input_bn(x)
                x = self.input_relu(x)
        else:
            raise ValueError(f"输入维度不正确: {x.dim()}, 期望3D (batch, channels, length) 或 4D (batch, channels, height, width)")
        
        # 步骤3: 不进行尺寸缩放，直接使用实际尺寸
        # (batch, 1, channels, 800) -> 保持不变，例如: (batch, 1, 256, 800)
        x = self.size_adapter(x)  # (batch, 1, actual_height, actual_width)，例如 (batch, 1, 256, 800)
        
        # Patch embedding
        x = self.patch_embed(x)  # (batch, hidden_dim, H', W')
        B, C, H, W = x.shape
        
        # 展平patches: (batch, hidden_dim, H', W') -> (batch, hidden_dim, num_patches) -> (batch, num_patches, hidden_dim)
        x = x.flatten(2).transpose(1, 2)  # (batch, num_patches, hidden_dim)
        
        # 计算实际的patch数量
        actual_num_patches = x.size(1)
        
        # 添加CLS token
        cls_token = self.class_token.expand(B, -1, -1)  # (batch, 1, hidden_dim)
        x = torch.cat([cls_token, x], dim=1)  # (batch, actual_num_patches + 1, hidden_dim)
        
        # 添加位置编码
        # 如果位置编码的序列长度不匹配，需要调整
        if x.size(1) != self.pos_embed.size(1):
            # 使用插值调整位置编码以匹配实际的patch数量
            pos_embed = self.pos_embed.transpose(1, 2)  # (1, hidden_dim, num_patches + 1)
            pos_embed = nn.functional.interpolate(
                pos_embed,
                size=x.size(1),
                mode='linear',
                align_corners=False
            )
            pos_embed = pos_embed.transpose(1, 2)  # (1, actual_num_patches + 1, hidden_dim)
        else:
            pos_embed = self.pos_embed
        
        x = x + pos_embed
        
        # Transformer编码器
        x = self.transformer(x)  # (batch, num_patches + 1, hidden_dim)
        
        # Layer norm
        x = self.encoder_norm(x)  # (batch, num_patches + 1, hidden_dim)
        
        # 使用CLS token（第一个token）作为特征
        x = x[:, 0]  # (batch, hidden_dim)
        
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
        # 使用encode方法提取特征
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
            'image_size': self.image_size,
            'patch_size': self.patch_size,
            'num_layers': self.num_layers,
            'hidden_dim': self.hidden_dim,
            'mlp_dim': self.mlp_dim,
            'num_heads': self.num_heads,
            'feature_dim': self.feature_dim,
            'use_initial_channel_selection': self.use_initial_channel_selection,
            'initial_channel_selection_method': self.initial_channel_selection_method,
            'initial_channel_selection_channels': self.initial_channel_selection_channels,
            'actual_height': self.actual_height,
            'actual_width': self.actual_width,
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
    image_size: int = 224,
    patch_size: int = 16,
    num_layers: int = 12,
    hidden_dim: int = 768,
    mlp_dim: int = 3072,
    num_heads: int = 12,
    use_initial_channel_selection: bool = False,
    initial_channel_selection_method: str = "differential_fusion",
    initial_channel_selection_channels: int = 256,
    device: Optional[str] = None
) -> ViTBloodPressure:
    """
    创建模型的便捷函数
    
    Args:
        input_channels: 输入通道数（480）
        input_height: 输入高度（480）
        input_width: 输入宽度（800）
        dropout: Dropout概率
        fc_hidden_size: 全连接层隐藏层大小
        pretrained: 是否使用预训练的ViT权重
        image_size: ViT期望的图像尺寸
        patch_size: patch大小
        num_layers: Transformer层数
        hidden_dim: 隐藏层维度
        mlp_dim: MLP维度
        num_heads: 注意力头数
        use_initial_channel_selection: 是否使用初始通道选择（differential_fusion）
        initial_channel_selection_method: 通道选择方法
        initial_channel_selection_channels: 通道选择输出通道数
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    model = ViTBloodPressure(
        input_channels=input_channels,
        input_height=input_height,
        input_width=input_width,
        dropout=dropout,
        fc_hidden_size=fc_hidden_size,
        pretrained=pretrained,
        image_size=image_size,
        patch_size=patch_size,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        mlp_dim=mlp_dim,
        num_heads=num_heads,
        use_initial_channel_selection=use_initial_channel_selection,
        initial_channel_selection_method=initial_channel_selection_method,
        initial_channel_selection_channels=initial_channel_selection_channels
    )
    
    # 将模型移动到指定设备
    device_obj = get_device(device)
    model = model.to(device_obj)
    
    return model


def load_config(config: dict, device: Optional[str] = None) -> ViTBloodPressure:
    """
    从配置字典加载模型
    
    Args:
        config: 配置字典，应包含以下键：
            - input_channels: 输入通道数（可选，默认为480）
            - input_height: 输入高度（可选，默认为480）
            - input_width: 输入宽度（可选，默认为800）
            - dropout: Dropout概率
            - fc_hidden_size: 全连接层隐藏层大小
            - pretrained: 是否使用预训练的ViT权重（可选，默认为False）
            - image_size: ViT期望的图像尺寸（可选，默认为224）
            - patch_size: patch大小（可选，默认为16）
            - num_layers: Transformer层数（可选，默认为12）
            - hidden_dim: 隐藏层维度（可选，默认为768）
            - mlp_dim: MLP维度（可选，默认为3072）
            - num_heads: 注意力头数（可选，默认为12）
            - use_initial_channel_selection: 是否使用初始通道选择（可选，默认为False）
            - initial_channel_selection_method: 通道选择方法（可选，默认为"differential_fusion"）
            - initial_channel_selection_channels: 通道选择输出通道数（可选，默认为256）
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
        image_size=config.get('image_size', 224),
        patch_size=config.get('patch_size', 16),
        num_layers=config.get('num_layers', 12),
        hidden_dim=config.get('hidden_dim', 768),
        mlp_dim=config.get('mlp_dim', 3072),
        num_heads=config.get('num_heads', 12),
        use_initial_channel_selection=config.get('use_initial_channel_selection', False),
        initial_channel_selection_method=config.get('initial_channel_selection_method', 'differential_fusion'),
        initial_channel_selection_channels=config.get('initial_channel_selection_channels', 256),
        device=device
    )


if __name__ == '__main__':
    # 测试模型
    print("=" * 60)
    print("测试ViT血压预测模型")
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
    model = create_model(
        input_channels=channels,
        input_height=height,
        input_width=width,
        dropout=0.5,
        fc_hidden_size=512,
        pretrained=False,
        image_size=224,
        patch_size=16,
        num_layers=12,
        hidden_dim=768,
        mlp_dim=3072,
        num_heads=12,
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
    print(f"  - 图像尺寸: {model_info['image_size']}")
    print(f"  - Patch大小: {model_info['patch_size']}")
    print(f"  - Transformer层数: {model_info['num_layers']}")
    print(f"  - 隐藏层维度: {model_info['hidden_dim']}")
    print(f"  - MLP维度: {model_info['mlp_dim']}")
    print(f"  - 注意力头数: {model_info['num_heads']}")
    print(f"  - 特征维度: {model_info['feature_dim']}")
    print(f"  - Dropout: {model_info['dropout']}")
    print(f"  - FC隐藏层大小: {model_info['fc_hidden_size']}")
