"""Core Joseki v0.3.0 abstractions: ledger, backends, metering proxy, grading, Elo, and HF export."""

from .arena import (
    RATING_VERSION,
    RULES_VERSION,
    load_match_records,
    run_tournament,
)
from .backends import AnthropicBackend, LLMBackend, OpenAIBackend, make_backend
from .contracts import ONNXContract, TensorSpec, validate_onnx
from .elo import compute_elo_ratings
from .execution import ContainerConfig, Execution
from .hardware import hardware_info
from .ledger import RunLedger
from .pool import (
    export_hf_dataset,
    pack_submission,
    publish_bundle,
    publish_hf_dataset,
    pull_pool,
    verify_bundle,
)
from .proxy import MeteringProxy
from .retrain import verify_immutable_files
from .task import CompetitiveTask, Entrant, MatchRecord, TaskSpec, ValidationResult

__all__ = [
    "AnthropicBackend",
    "CompetitiveTask",
    "ContainerConfig",
    "Entrant",
    "Execution",
    "LLMBackend",
    "MatchRecord",
    "MeteringProxy",
    "ONNXContract",
    "TensorSpec",
    "validate_onnx",
    "OpenAIBackend",
    "RATING_VERSION",
    "RULES_VERSION",
    "RunLedger",
    "TaskSpec",
    "ValidationResult",
    "compute_elo_ratings",
    "export_hf_dataset",
    "hardware_info",
    "load_match_records",
    "make_backend",
    "pack_submission",
    "publish_bundle",
    "publish_hf_dataset",
    "pull_pool",
    "run_tournament",
    "verify_bundle",
    "verify_immutable_files",
]
