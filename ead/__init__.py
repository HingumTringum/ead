from .processes import EvenProcess
try:                                   # torch-dependent (diagnostics 1 and 2)
    from .models import TinyTransformer, NGramTable, StateMachine, train_transformer
    from .diagnostics.scaling_shape import ScalingShapeDiagnostic
    from .diagnostics.type_test import TypeTestDiagnostic
except ModuleNotFoundError:            # diagnostic 3 (window spectrum) needs neither
    pass
from .diagnostics.window_spectrum import WindowSpectrumDiagnostic
