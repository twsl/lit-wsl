from torch import Tensor
from torchvision import tv_tensors as tvt

from lit_wsl.data.batch_tensor_class import BatchTensorClass
from lit_wsl.data.vision.label import Label
from lit_wsl.data.vision.tv_tensor_class import TVTensorClass


class Frame(TVTensorClass):
    """Tensor-backed image sample and annotation record."""

    image_id: Tensor
    image: tvt.Image
    boxes: tvt.BoundingBoxes
    masks: tvt.Mask
    labels: Label

    keypoints: tvt.KeyPoints | None = None
    area: Tensor | None = None
    iscrowd: Tensor | None = None


class FrameBatch(BatchTensorClass[Frame]):
    """Batch of Frame samples."""
