try:                                   # torch-dependent
    from .scaling_shape import ScalingShapeDiagnostic
    from .type_test import TypeTestDiagnostic
except ModuleNotFoundError:
    pass
from .window_spectrum import WindowSpectrumDiagnostic
