"""Backend-free project contracts and their generic interpreters."""

from eleos.projects.command_benchmark import CommandBenchmark
from eleos.projects.inventory import ProjectInventory
from eleos.projects.models import (
    CommandSpec,
    DiscoveryReport,
    ExecutionPlan,
    MeasurementPlan,
    OptimizationMode,
    PlanOverrides,
    ResultAssertions,
    SessionGoal,
    ValidationPlan,
    ValidationStep,
)
from eleos.projects.runtime import ProjectRuntime, command_run_config
from eleos.projects.session_detector import (
    SessionContract,
    SessionDetector,
    parse_command_spec,
)

__all__ = [
    "CommandBenchmark",
    "CommandSpec",
    "DiscoveryReport",
    "ExecutionPlan",
    "MeasurementPlan",
    "OptimizationMode",
    "PlanOverrides",
    "ResultAssertions",
    "SessionGoal",
    "ProjectInventory",
    "ProjectRuntime",
    "command_run_config",
    "SessionContract",
    "SessionDetector",
    "parse_command_spec",
    "ValidationPlan",
    "ValidationStep",
]
