"""
双层堆叠RNN模型，用于从PPG时序信号预测血压（SBP和DBP）
输入: (batch, channel, points_len) 的PPG时序信号
输出: SBP和DBP两个血压预测值
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
import time

class StackedRNNBloodPressure(nn.Module):
    """
    双层堆叠RNN模型，用于血压预测
    
    架构：
    - 输入层：PPG时序信号特征序列
    - 隐藏层：两层堆叠的RNN
    - Dropout层：防止过拟合
    - 输出层：两个全连接层分别输出SBP和DBP
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.5,
        bidirectional: bool = False,
        fc_hidden_size: int = 32,
        nonlinearity: str = 'tanh'
    ):
        """
        初始化模型
        
        Args:
            input_channels: 输入通道数（PPG信号的特征维度）
            hidden_size: RNN隐藏层大小
            num_layers: RNN层数（应该为2，表示两层堆叠）
            dropout: Dropout概率
            bidirectional: 是否使用双向RNN
            fc_hidden_size: 全连接层隐藏层大小
            nonlinearity: 非线性激活函数，'tanh' 或 'relu'
        """
        super(StackedRNNBloodPressure, self).__init__()
        
        self.input_channels = input_channels
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.fc_hidden_size = fc_hidden_size
        self.nonlinearity = nonlinearity
        
        # 计算RNN输出维度（双向时是2倍）
        rnn_output_size = hidden_size * (2 if bidirectional else 1)
        
        # 创建多层堆叠RNN
        self.rnn_list = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                # 第一层：输入是input_channels
                layer_input_size = input_channels
            else:
                # 后续层：输入是前一层RNN的输出大小
                layer_input_size = rnn_output_size
            self.rnn_list.append(nn.RNN(
                input_size=layer_input_size,
                hidden_size=hidden_size,
                num_layers=1,
                batch_first=True,
                bidirectional=bidirectional,
                nonlinearity=nonlinearity
            ))
        # Dropout层
        self.dropout_layer = nn.Dropout(dropout)
        
        # RNN输出层（用于提取最终特征）
        # 使用最后一个时间步的输出
        self.rnn_output_size = rnn_output_size
        
        # 全连接层 - SBP预测
        self.fc_sbp = nn.Sequential(
            nn.Linear(rnn_output_size, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden_size, 1)  # 输出单个SBP值
        )
        
        # 全连接层 - DBP预测
        self.fc_dbp = nn.Sequential(
            nn.Linear(rnn_output_size, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden_size, 1)  # 输出单个DBP值
        )
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码器：提取全连接层之前的特征（不包含dropout）
        
        Args:
            x: 输入张量，形状为 (batch, channel, points_len)
               会自动转换为 (batch, points_len, channel) 格式
        
        Returns:
            features: 特征张量，形状为 (batch, rnn_output_size)
        """
        # 输入形状转换: (batch, channel, points_len) -> (batch, points_len, channel)
        # 将channel维度作为特征，points_len作为序列长度
        x = x.transpose(1, 2)  # (batch, channel, points_len) -> (batch, points_len, channel)
        
        # 通过多层堆叠RNN
        for rnn in self.rnn_list:
            x, h = rnn(x)
        # rnn_out: (batch, points_len, hidden_size * num_directions)
        
        # 取最后一个时间步的输出
        rnn_final = x[:, -1, :]  # (batch, hidden_size * num_directions)
        
        return rnn_final
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, channel, points_len)
               会自动转换为 (batch, points_len, channel) 格式
        
        Returns:
            sbp: 收缩压预测值，形状为 (batch, 1)
            dbp: 舒张压预测值，形状为 (batch, 1)
        """
        # 使用encode方法提取特征
        rnn_final = self.encode(x)  # (batch, rnn_output_size)
        
        # Dropout
        rnn_final = self.dropout_layer(rnn_final)
        
        # 通过两个全连接层分别预测SBP和DBP
        # FC层直接输出归一化的值（例如1.2表示120mmHg），计算误差时需要乘以100恢复真实值
        sbp = self.fc_sbp(rnn_final)  # (batch, 1) 输出归一化值，如1.2表示120mmHg
        dbp = self.fc_dbp(rnn_final)  # (batch, 1) 输出归一化值，如0.8表示80mmHg
        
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
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'dropout': self.dropout,
            'bidirectional': self.bidirectional,
            'fc_hidden_size': self.fc_hidden_size,
            'nonlinearity': self.nonlinearity,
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
    input_channels: int = 1,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.5,
    bidirectional: bool = False,
    fc_hidden_size: int = 32,
    nonlinearity: str = 'tanh',
    device: Optional[str] = None
) -> StackedRNNBloodPressure:
    """
    创建模型的便捷函数
    
    Args:
        input_channels: 输入通道数
        hidden_size: RNN隐藏层大小
        num_layers: RNN层数
        dropout: Dropout概率
        bidirectional: 是否使用双向RNN
        fc_hidden_size: 全连接层隐藏层大小
        nonlinearity: 非线性激活函数，'tanh' 或 'relu'
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    model = StackedRNNBloodPressure(
        input_channels=input_channels,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        bidirectional=bidirectional,
        fc_hidden_size=fc_hidden_size,
        nonlinearity=nonlinearity
    )
    
    # 将模型移动到指定设备
    device_obj = get_device(device)
    model = model.to(device_obj)
    
    return model


def load_config(config: dict, device: Optional[str] = None) -> StackedRNNBloodPressure:
    """
    从配置字典加载模型
    
    Args:
        config: 配置字典，应包含以下键：
            - input_channels: 输入通道数
            - hidden_size: RNN隐藏层大小
            - num_layers: RNN层数
            - dropout: Dropout概率
            - bidirectional: 是否使用双向RNN
            - fc_hidden_size: 全连接层隐藏层大小
            - nonlinearity: 非线性激活函数（可选，默认为'tanh'）
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    return create_model(
        input_channels=config['input_channels'],
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        bidirectional=config['bidirectional'],
        fc_hidden_size=config['fc_hidden_size'],
        nonlinearity=config.get('nonlinearity', 'tanh'),
        device=device
    )


if __name__ == '__main__':
    # 测试模型
    print("=" * 60)
    print("测试双层堆叠RNN血压预测模型")
    print("=" * 60)
    
    # 设备设置（None表示自动检测，也可以手动指定 'cpu' 或 'cuda'）
    device = None  # 自动检测设备
    # device = 'cpu'  # 强制使用CPU
    # device = 'cuda'  # 强制使用CUDA（如果可用）
    
    device_obj = get_device(device)
    print(f"\n使用设备: {device_obj}")
    if device_obj.type == 'cuda':
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")
        print(f"CUDA版本: {torch.version.cuda}")
    
    batch_size = 256
    channels = 6
    points_len = 800
    
    # 创建模型（会自动移动到指定设备）
    model = create_model(
        input_channels=channels,
        hidden_size=64,
        num_layers=2,
        dropout=0.5,
        bidirectional=False,
        fc_hidden_size=32,
        nonlinearity='tanh',
        device=device
    )

    # 创建随机输入: (batch, channel, points_len)
    # 注意：输入数据也需要移动到相同的设备
    x = torch.randn(batch_size, channels, points_len, device=device_obj)
    print(f"\n输入形状: {x.shape}")
    
    # 前向传播
    model.eval()
    with torch.no_grad():
        # 预热（GPU首次运行可能较慢）
        _ = model(x)
        
        time_start = time.time()
        test_batch_size = 1000
        for _ in range(test_batch_size):
            sbp, dbp = model(x)
        time_end = time.time()
        avg_time = (time_end - time_start) / test_batch_size
        print(f"\n推理时间: {avg_time*1000:.2f}毫秒/batch ({avg_time:.4f}秒/batch)")
    
    print(f"SBP输出形状: {sbp.shape}")
    print(f"DBP输出形状: {dbp.shape}")

