try:                                   # torch-dependent
    from .scaling_shape import ScalingShapeDiagnostic
    from .type_test import TypeTestDiagnostic
except ModuleNotFoundError:
    pass
from .window_spectrum import WindowSpectrumDiagnostic

# --- v2 function battery (torch-free) ----------------------------------------
from .function_battery import (SingleStepDiagnostic, CompositionDiagnostic,
                               fit_per_step_fidelity)
from .rollout import RolloutDiagnostic, RolloutItem
from .effective_depth import (EffectiveDepthDiagnostic, DepthProbe, CopyProbe,
                              ParityDepthProbe, Dyck2DepthProbe)
