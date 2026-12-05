"""Public-API acceptance probe for a filtered RunState checkpoint."""

import asyncio
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from agents import Agent, RunConfig, Runner, RunState, SQLiteSession, UserError, handoff
from agents.decorators import tool
from agents.extensions.handoff_filters import remove_all_tools
from agents.testing import ScriptedModel, assistant_message, function_call


CALL_ID = "record-once"
RESULT = "synthetic result to omit"
MISSING = "RunState completed tool invocation does not match a restored tool call and output."
CONFIG = RunConfig(tracing_disabled=True, nest_handoff_history=False)


def discard_saved_result(value):
    """Drop the target output from every serialized copy of the history."""
    if isinstance(value, list):
        return [
            discard_saved_result(item)
            for item in value
            if not is_target_output(item)
        ]
    if isinstance(value, dict):
        return {key: discard_saved_result(item) for key, item in value.items()}
    return value


def is_target_output(item):
    if not isinstance(item, dict):
        return False
    raw = item.get("raw_item", item)
    return (
        isinstance(raw, dict)
        and raw.get("type") == "function_call_output"
        and raw.get("call_id") == CALL_ID
    )


class HandoffCheckpointTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "history.sqlite"
        self.calls = Counter()

        @tool
        async def record(value: str) -> str:
            self.calls["record"] += 1
            return RESULT

        @tool(needs_approval=True)
        async def confirm() -> str:
            self.calls["confirm"] += 1
            return "confirmed"

        self.record, self.confirm = record, confirm

    def graph(self, model, filtered=True):
        receiver = Agent(name="Receiver", model=model, tools=[self.record, self.confirm])
        return Agent(
            name="Start",
            model=model,
            tools=[self.record],
            handoffs=[handoff(receiver, input_filter=remove_all_tools if filtered else None)],
        )

    async def run_step(self, streamed, agent, run_input):
        session = SQLiteSession("checks", self.db)
        try:
            if streamed:
                result = Runner.run_streamed(agent, run_input, run_config=CONFIG, session=session)
                async for _ in result.stream_events():
                    pass
            else:
                result = await Runner.run(agent, run_input, run_config=CONFIG, session=session)
            return result, await session.get_items()
        finally:
            session.close()

    async def pause(self, streamed, filtered=True):
        model = ScriptedModel([
            [
                function_call("record", {"value": "A"}, call_id=CALL_ID, item_id="original"),
                function_call("transfer_to_receiver", {}, call_id="handoff"),
            ],
            [function_call("confirm", {}, call_id="confirmation")],
        ])
        graph = self.graph(model, filtered)
        paused, saved = await self.run_step(streamed, graph, "record and confirm")
        self.assertEqual(self.calls, {"record": 1})
        self.assertEqual(len(paused.interruptions), 1)
        state = paused.to_state()
        checkpoint = json.loads(json.dumps(state.to_json()))
        self.assertEqual(RESULT in json.dumps(checkpoint), not filtered)
        self.assertEqual(RESULT in json.dumps(saved), not filtered)
        self.assertEqual(RESULT in json.dumps(model.calls[1].input), not filtered)
        return graph, state, checkpoint

    async def check_resume(self, streamed, serialized):
        graph, state, checkpoint = await self.pause(streamed)
        # Change the item ID so a match must use the tool invocation identity.
        replay = function_call("record", {"value": "A"}, call_id=CALL_ID, item_id="replay")
        model = ScriptedModel([[replay], [assistant_message("done")]])
        if serialized:
            graph = self.graph(model)
            state = await RunState.from_json(graph, checkpoint)
        else:
            graph.model.extend([[replay], [assistant_message("done")]])
            model = graph.model
        (approval,) = state.get_interruptions()
        state.approve(approval)
        final, saved = await self.run_step(streamed, graph, state)
        self.assertEqual(final.final_output, "done")
        self.assertEqual(self.calls, {"record": 1, "confirm": 1})
        self.assertNotIn(RESULT, json.dumps(saved))
        self.assertNotIn(RESULT, json.dumps([call.input for call in model.calls]))

        later_model = ScriptedModel([[assistant_message("later")]])
        later = Agent(name="Later", model=later_model)
        _, saved = await self.run_step(streamed, later, "another turn")
        self.assertNotIn(RESULT, json.dumps(later_model.calls[0].input))
        self.assertNotIn(RESULT, json.dumps(saved))

    async def test_filter_control_in_memory(self):
        await asyncio.wait_for(self.check_resume(streamed=False, serialized=False), 10)

    async def test_filter_checkpoint_runner(self):
        await asyncio.wait_for(self.check_resume(streamed=False, serialized=True), 10)

    async def test_filter_checkpoint_streamed(self):
        await asyncio.wait_for(self.check_resume(streamed=True, serialized=True), 10)

    async def test_unexplained_missing_output_is_rejected(self):
        graph, _, checkpoint = await asyncio.wait_for(self.pause(streamed=False, filtered=False), 10)
        healthy = await RunState.from_json(graph, checkpoint)
        self.assertEqual(len(healthy.get_interruptions()), 1)
        missing = discard_saved_result(checkpoint)
        # Keep the generated-to-session index aligned after deleting the output.
        kept_session_indexes = (
            index for index, item in enumerate(checkpoint["session_items"])
            if not is_target_output(item)
        )
        session_remap = {old: new for new, old in enumerate(kept_session_indexes)}
        missing["generated_session_item_indexes"] = [
            session_remap.get(index)
            for item, index in zip(
                checkpoint["generated_items"],
                checkpoint["generated_session_item_indexes"],
                strict=True,
            )
            if not is_target_output(item)
        ]
        self.assertNotIn(RESULT, json.dumps(missing))
        with self.assertRaisesRegex(UserError, MISSING):
            await RunState.from_json(graph, missing)
        self.assertEqual(self.calls, {"record": 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
