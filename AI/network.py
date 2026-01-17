"""AlphaZero-style neural network architecture.

Simplified for a 5×6 board with limited GPU resources:
- Input: 13 planes (10 piece planes + side-to-move + repetition + halfmove clock)
- Output: policy (430 moves) + value (-1 to 1)

Note: This variant has no knights, so only 5 piece types × 2 colors = 10 piece planes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


# Enable cuDNN benchmark for faster convolutions (set at module import)
if torch.backends.cudnn.is_available():
    torch.backends.cudnn.benchmark = True


class ResidualBlock(nn.Module):
    """Pre-activation residual block with batch normalization."""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + residual
        return F.relu(out)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""
    
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        # Global average pooling
        y = x.view(b, c, -1).mean(dim=2)
        # Excitation
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y))
        # Scale
        return x * y.view(b, c, 1, 1)


class ResidualBlockSE(nn.Module):
    """Residual block with Squeeze-and-Excitation."""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = out + residual
        return F.relu(out)


class BetaZeroNet(nn.Module):
    """
    AlphaZero-style dual-headed neural network.
    
    Architecture:
    - Input: (batch, 13, 6, 5)
    - Stem: 3×3 conv to expand channels
    - Body: Stack of residual blocks
    - Policy head: 1×1 conv → FC → policy logits
    - Value head: 1×1 conv → FC → tanh
    """
    
    def __init__(
        self,
        board_height: int = 6,
        board_width: int = 5,
        num_planes: int = 13,
        num_channels: int = 64,
        num_res_blocks: int = 6,
        policy_size: int = 3600,
        use_se: bool = True,
    ):
        super().__init__()
        
        self.board_height = board_height
        self.board_width = board_width
        self.board_size = board_height * board_width
        self.policy_size = policy_size
        
        # Stem - expand input to feature channels
        self.stem_conv = nn.Conv2d(num_planes, num_channels, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(num_channels)
        
        # Residual tower
        block_class = ResidualBlockSE if use_se else ResidualBlock
        self.res_blocks = nn.Sequential(
            *[block_class(num_channels) for _ in range(num_res_blocks)]
        )
        
        # Policy head
        self.policy_conv = nn.Conv2d(num_channels, 32, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * self.board_size, policy_size)
        
        # Value head
        self.value_conv = nn.Conv2d(num_channels, 8, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(8)
        self.value_fc1 = nn.Linear(8 * self.board_size, 128)
        self.value_fc2 = nn.Linear(128, 1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using He initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        # Small random initialization for the final value layer
        # (Zero init slows early training as all positions evaluate to 0)
        nn.init.uniform_(self.value_fc2.weight, -0.01, 0.01)
        nn.init.zeros_(self.value_fc2.bias)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Board tensor of shape (batch, num_planes, height, width)
        
        Returns:
            policy_logits: (batch, policy_size) - unnormalized log probabilities
            value: (batch, 1) - position evaluation in [-1, 1]
        """
        # Stem
        x = F.relu(self.stem_bn(self.stem_conv(x)))
        
        # Residual tower
        x = self.res_blocks(x)
        
        # Policy head
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = p.view(p.size(0), -1)
        p = self.policy_fc(p)
        
        # Value head
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        v = torch.tanh(self.value_fc2(v))
        
        return p, v
    
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Inference with softmax policy.
        
        Args:
            x: Board tensor of shape (batch, num_planes, height, width)
        
        Returns:
            policy: (batch, policy_size) - probability distribution
            value: (batch, 1) - position evaluation
        """
        with torch.no_grad():
            policy_logits, value = self.forward(x)
            policy = F.softmax(policy_logits, dim=1)
        return policy, value


def create_network(
    config: Optional["TrainingConfig"] = None,
    device: Optional[str] = None,
    use_jit: bool = True,
) -> BetaZeroNet:
    """
    Create and initialize an BetaZero network.
    
    Args:
        config: Training configuration (uses defaults if None)
        device: Device to place the network on (uses config.device if None)
        use_jit: Whether to apply TorchScript JIT compilation for faster inference
    
    Returns:
        Initialized BetaZeroNet
    """
    if config is None:
        from .config import TrainingConfig
        config = TrainingConfig()
    
    # Use config device if not specified
    if device is None:
        device = config.device
    
    # Enable cuDNN benchmark if configured
    if config.cudnn_benchmark and torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = True
    
    model = BetaZeroNet(
        board_height=config.board_height,
        board_width=config.board_width,
        num_planes=config.num_planes,
        num_channels=config.num_channels,
        num_res_blocks=config.num_res_blocks,
        policy_size=config.policy_size,
        use_se=True,
    )
    
    model = model.to(device)
    
    # Apply TorchScript JIT compilation for faster inference
    # Note: We trace the model with a sample input for optimal performance
    if use_jit and config.use_jit and device != "cpu":
        try:
            # Create sample input for tracing
            sample_input = torch.randn(
                1, config.num_planes, config.board_height, config.board_width,
                device=device
            )
            # Use torch.jit.trace for inference optimization
            # We wrap in a try-except as JIT can fail with some configurations
            model = torch.jit.trace(model, sample_input, check_trace=False)
            model = torch.jit.optimize_for_inference(model)
            print("TorchScript JIT compilation enabled")
        except Exception as e:
            print(f"Warning: TorchScript JIT compilation failed: {e}")
            print("Falling back to eager mode")
    
    return model


def create_network_for_training(
    config: Optional["TrainingConfig"] = None,
    device: Optional[str] = None,
) -> BetaZeroNet:
    """
    Create network specifically for training (no JIT).
    
    JIT compilation interferes with gradient computation,
    so we use this for training and the JIT version for inference.
    """
    if config is None:
        from .config import TrainingConfig
        config = TrainingConfig()
    
    if device is None:
        device = config.device
    
    if config.cudnn_benchmark and torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = True
    
    model = BetaZeroNet(
        board_height=config.board_height,
        board_width=config.board_width,
        num_planes=config.num_planes,
        num_channels=config.num_channels,
        num_res_blocks=config.num_res_blocks,
        policy_size=config.policy_size,
        use_se=True,
    )
    
    return model.to(device)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
