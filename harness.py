"""Coordinate task initialization and the autonomous agent loop."""

from ple_agent.loop import ToolCallingAgent
from ple_agent.model_client import ModelClient
from ple_agent.task_state import TaskState
from ple_agent.telemetry import Telemetry
from ple_agent.tools import TaskTools


async def solve(session: "taskbridge.Session") -> str:
    """Run the model-driven agent for one evaluator task session."""
    state = TaskState.from_session(session)
    telemetry = Telemetry(session)
    await telemetry.log(f"Initialized task session in {state.workdir}.")
    agent = ToolCallingAgent(
        model=ModelClient(),
        tools=TaskTools(session),
        telemetry=telemetry,
    )
    return await agent.run(state)
