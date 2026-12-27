from tensordict import TensorClass as TensorDictClass
from tensordict import is_inexact


class TensorClass(TensorDictClass):
    """TensorClass that only applies dtype casts to inexact tensors."""

    _cast_filter = staticmethod(is_inexact)


__all__ = ["TensorClass"]
