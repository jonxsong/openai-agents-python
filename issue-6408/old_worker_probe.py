import asyncio
import copy
import json
import platform
from importlib.metadata import version

import agents
from agents import Agent, RunConfig, Runner, RunState, UserError, handoff
from agents.decorators import tool
from agents.extensions.handoff_filters import remove_all_tools
from agents.testing import ScriptedModel, function_call


@tool
def lookup() -> str:
    return "synthetic lookup result"


@tool(needs_approval=True)
def confirm() -> str:
    return "confirmed"


async def snapshot(input_filter):
    model = ScriptedModel([
        [
            function_call("lookup", {}, call_id="lookup"),
            function_call("transfer_to_receiver", {}, call_id="handoff"),
        ],
        [function_call("confirm", {}, call_id="confirm")],
    ])
    receiver = Agent(name="Receiver", model=model, tools=[confirm])
    start = Agent(
        name="Start",
        model=model,
        tools=[lookup],
        handoffs=[handoff(receiver, input_filter=input_filter)],
    )
    paused = await Runner.run(
        start, "check status", run_config=RunConfig(tracing_disabled=True)
    )
    assert len(paused.interruptions) == 1
    return start, json.loads(json.dumps(paused.to_state().to_json()))


async def rejected(label, agent, payload, reason):
    try:
        await RunState.from_json(agent, payload)
    except UserError as exc:
        assert reason in str(exc), exc
        print(f"{label}: UserError: {exc}")
    else:
        raise AssertionError(f"{label}: unexpectedly restored")


async def main():
    print(f"{platform.platform()}, Python {platform.python_version()}")
    print(", ".join(f"{pkg}=={version(pkg)}" for pkg in ("openai-agents", "openai", "pydantic")))
    print(f"agents imported from {agents.__file__}")

    agent, ordinary = await snapshot(None)
    assert ordinary["$schemaVersion"] == "1.26"
    restored = await RunState.from_json(agent, ordinary)
    assert len(restored.get_interruptions()) == 1
    print("ordinary SDK-generated schema 1.26: restored one pending approval")

    agent, filtered = await snapshot(remove_all_tools)
    assert filtered["$schemaVersion"] == "1.26"
    assert "synthetic lookup result" not in json.dumps(filtered)
    assert filtered["context"]["tool_invocations"]["lookup"]["completed"] is True
    await rejected(
        "filtered SDK-generated schema 1.26",
        agent,
        filtered,
        "completed tool invocation does not match a restored tool call and output",
    )

    marker_sample = copy.deepcopy(filtered)
    marker_sample["context"]["tool_invocations"]["lookup"]["output_omitted_by_filter"] = True
    await rejected(
        "sample marker under schema 1.26",
        agent,
        marker_sample,
        "completed tool invocation does not match a restored tool call and output",
    )
    hypothetical = {**marker_sample, "$schemaVersion": "1.27"}
    await rejected(
        "sample marker with hypothetical schema label 1.27",
        agent,
        hypothetical,
        "Run state schema version is not supported",
    )


if __name__ == "__main__":
    asyncio.run(main())
