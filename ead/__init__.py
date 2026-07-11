from .processes import EvenProcess
try:                                   # torch-dependent (diagnostics 1 and 2)
    from .models import TinyTransformer, NGramTable, StateMachine, train_transformer
    from .diagnostics.scaling_shape import ScalingShapeDiagnostic
    from .diagnostics.type_test import TypeTestDiagnostic
except ModuleNotFoundError:            # diagnostic 3 (window spectrum) needs neither
    pass
from .diagnostics.window_spectrum import WindowSpectrumDiagnostic

# --- v2 function battery (torch-free) ----------------------------------------
from .tasks import Item, Task, ParityTask, Dyck2Task, KVTask
from .backends import (Backend, normalize_answer, MLXBackend, OllamaBackend,
                       ScriptedBackend, OracleBackend, NoisyOracleBackend)
from .diagnostics.function_battery import (SingleStepDiagnostic,
                                           CompositionDiagnostic,
                                           fit_per_step_fidelity)
from .diagnostics.rollout import RolloutDiagnostic, RolloutItem
from .diagnostics.effective_depth import (EffectiveDepthDiagnostic, DepthProbe,
                                          CopyProbe, ParityDepthProbe,
                                          Dyck2DepthProbe)
from .runner import (ModelSpec, discover_models, budget_for, run_model,
                     safe_name)
