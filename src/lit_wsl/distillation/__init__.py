from lit_wsl.distillation.adapters import ChannelProjectionAdapter, MeanFeatureAdapter
from lit_wsl.distillation.algorithms import DistillationAlgorithm, StandardDistillationAlgorithm
from lit_wsl.distillation.batch_adapter import BatchAdapter
from lit_wsl.distillation.distillation_batch import DistillationBatch
from lit_wsl.distillation.distillation_context import DistillationContext
from lit_wsl.distillation.distillation_lightning_module import DistillationLightningModule
from lit_wsl.distillation.distillation_result import DistillationResult
from lit_wsl.distillation.features import FeatureCapture, FeatureRef
from lit_wsl.distillation.losses import (
    CallableDistillationLoss,
    CompositeDistillationLoss,
    DistillationLoss,
    FeatureMSELoss,
    LinearWarmupSchedule,
    LossWeightSchedule,
    TemperatureKDLoss,
    WeightedDistillationLoss,
)
from lit_wsl.distillation.model_invocation import ModelInvocation
from lit_wsl.distillation.policies import FrozenTeacherPolicy, TeacherPolicy
