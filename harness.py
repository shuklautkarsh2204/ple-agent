"""Coordinate task initialization and the current minimum harness behavior."""

from ple_agent.task_state import TaskState
from ple_agent.telemetry import Telemetry


async def solve(session: "taskbridge.Session") -> str:
    """Initialize a task session and report the current implementation scope.

    The reasoning and tool-use loop is intentionally not implemented yet.
    """
    state = TaskState.from_session(session)
    telemetry = Telemetry(session)
    message = (
        "Task received, but autonomous task execution is not implemented in "
        "this milestone. No deliverables were created."
    )
    session.final_message = message
    await telemetry.log(
        f"Initialized task session in {state.workdir}; agent loop is pending."
    )
    return message
