from enum import StrEnum
from typing import Literal

import torch
from torch import Tensor, nn


class WeightInitMethod(StrEnum):
    CONSTANT = "constant"
    XAVIER = "xavier"
    NORMAL = "normal"
    UNIFORM = "uniform"
    KAIMING = "kaiming"


# Keep bias_init_with_prob as a standalone function if it's used elsewhere independently
def bias_init_with_prob(prior_prob: float = 0.5) -> float:
    """Initialize conv/fc bias value according to giving probability."""
    prior_prob_tensor = torch.tensor(prior_prob)
    bias_init = -torch.log((1 - prior_prob_tensor) / prior_prob_tensor)
    return float(bias_init.item())


class WeightInitializer:
    """Callable class for initializing the weights and biases of a PyTorch module.

    Selects and applies a specific initialization strategy based on the name
    provided during instantiation.

    Args:
        name: The initialization method.

    Raises:
        ValueError: If an unsupported initialization name is provided.
    """

    def __init__(self, name: WeightInitMethod) -> None:
        self.name = name

    def __call__(self, module: nn.Module, **kwargs) -> None:
        """Applies the selected weight and bias initialization to the given module.

        Args:
            module: The module to initialize.
            **kwargs: Additional keyword arguments specific to the chosen
                initialization method. See individual methods for details.
        """
        # Use the string value of the enum member to find the method
        init_func_name = f"_{self.name.value}_init"
        init_func = getattr(self, init_func_name, None)
        if init_func:
            init_func(module, **kwargs)
        else:
            # This should not happen due to the check in __init__
            raise RuntimeError(f"Internal error: Initialization method '{self.name.value}' not found.")

    def _constant_init(self, module: nn.Module, val: float = 0.0, bias: float = 0.0) -> None:
        """Initializes with constant values."""
        if hasattr(module, "weight") and isinstance(module.weight, Tensor):
            nn.init.constant_(module.weight, val)
        if hasattr(module, "bias") and isinstance(module.bias, Tensor):
            nn.init.constant_(module.bias, bias)

    def _xavier_init(
        self,
        module: nn.Module,
        gain: float = 1.0,
        bias: float = 0.0,
        distribution: Literal["uniform", "normal"] = "normal",
    ) -> None:
        """Initializes using Xavier initialization."""
        if distribution not in ["uniform", "normal"]:
            raise ValueError(f"Unsupported distribution: {distribution}")
        if hasattr(module, "weight") and isinstance(module.weight, Tensor):
            weight = module.weight
            if weight.dim() < 2:
                # Fallback for 1D weights
                if distribution == "uniform":
                    self._uniform_init(module, bias=bias)
                else:
                    self._normal_init(module, bias=bias)
            elif distribution == "uniform":
                nn.init.xavier_uniform_(weight, gain=gain)
            else:  # distribution == "normal"
                nn.init.xavier_normal_(weight, gain=gain)
        if hasattr(module, "bias") and isinstance(module.bias, Tensor):
            nn.init.constant_(module.bias, bias)

    def _normal_init(self, module: nn.Module, mean: float = 0.0, std: float = 1.0, bias: float = 0.0) -> None:
        """Initializes with a normal distribution."""
        if hasattr(module, "weight") and isinstance(module.weight, Tensor):
            nn.init.normal_(module.weight, mean, std)
        if hasattr(module, "bias") and isinstance(module.bias, Tensor):
            nn.init.constant_(module.bias, bias)

    def _uniform_init(self, module: nn.Module, a: float = 0.0, b: float = 1.0, bias: float = 0.0) -> None:
        """Initializes with a uniform distribution."""
        if hasattr(module, "weight") and isinstance(module.weight, Tensor):
            nn.init.uniform_(module.weight, a, b)
        if hasattr(module, "bias") and isinstance(module.bias, Tensor):
            nn.init.constant_(module.bias, bias)

    def _kaiming_init(
        self,
        module: nn.Module,
        mode: nn.init._FanMode = "fan_out",
        nonlinearity: nn.init._NonlinearityType = "relu",
        bias: float = 0.0,
        distribution: Literal["uniform", "normal"] = "normal",
    ) -> None:
        """Initializes using Kaiming initialization."""
        if distribution not in ["uniform", "normal"]:
            raise ValueError(f"Unsupported distribution: {distribution}")
        if hasattr(module, "weight") and isinstance(module.weight, Tensor):
            weight = module.weight
            if weight.dim() < 2:
                # Fallback for 1D weights
                if distribution == "uniform":
                    self._uniform_init(module, bias=bias)
                else:
                    self._normal_init(module, bias=bias)
            elif distribution == "uniform":
                nn.init.kaiming_uniform_(weight, mode=mode, nonlinearity=nonlinearity)
            else:  # distribution == "normal"
                nn.init.kaiming_normal_(weight, mode=mode, nonlinearity=nonlinearity)
        if hasattr(module, "bias") and isinstance(module.bias, Tensor):
            nn.init.constant_(module.bias, bias)
