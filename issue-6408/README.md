# Keep a filtered tool result out of a restored run

This is a design and a pair of standalone probes for openai/openai-agents-python#6408. Mark asked for evidence before we change the RunState format.

## What should happen

Say a tool runs in the same turn as a handoff. The handoff filter removes the tool’s result, and the receiving agent then pauses for approval. We should be able to save the checkpoint, restore it on another worker, and approve the pending tool. If the model repeats the original call, the SDK should remember that it already ran. The removed result should stay out of the checkpoint, the SQLite session, and later model input.

The current writer keeps the completion record, which is important because it prevents replay. The reader also requires a saved output for every completed invocation. That leaves it unable to distinguish a result removed by the filter from one lost by mistake. The `input_items` workaround keeps the result in history, which can send it back to the model in a later run.

## Proposed change

Build on @Retsumdk’s idea by recording the omission on the existing completed invocation. The SDK would set it when the handoff filter actually removes that invocation’s committed output from retained history. The record would capture the fact of the omission without the result itself. An `input_items`-only filter that still retains the output would keep today’s behavior.

On restore, keep the existing identity and lifecycle checks. Use the omission only to allow the corresponding missing output. The raw model response can still identify the call when the filter removes it from visible history. An unexplained missing output should still raise the existing error. The marker should never mark a pending call complete or authorize any tool call.

## What I checked

`regression_probe.py` uses a local `ScriptedModel` and a temporary, file-backed SQLite session. It closes and reopens the session across the checkpoint boundary. After approval, the model emits the original call ID, tool name, and arguments with a different model item ID. The test expects the workflow to finish with one execution of the completed tool and one execution of the approved tool. It also checks the exact synthetic result against the checkpoint, SQLite, the resumed model input, and model input from a fresh run with the same session.

| Case | Observed on 0.26.2 |
| --- | --- |
| Filtered run, resume in memory | Finishes, suppresses the repeated call, and keeps the result out of saved history and the later request. |
| Filtered run, restore JSON with `Runner.run` | Result absent from JSON and SQLite. Restore raises the reported `UserError` before approval or replay. |
| Filtered run, restore JSON with `Runner.run_streamed` | Same restore failure. |
| Unfiltered checkpoint, remove only the completed output | The original checkpoint restores. The modified copy raises the same `UserError` while the invocation record remains intact. |

The two serialized acceptance cases are expected to fail against the released SDK. Their resume assertions describe what a candidate fix needs to pass. The in-memory control already reaches the model replay and the later SQLite-backed run.

## What an older worker sees

I ran `old_worker_probe.py` with the published 0.26.2 wheel. It restored an ordinary schema 1.26 checkpoint. It rejected the filtered 1.26 checkpoint with the missing-output error. Adding a sample omission field under the same 1.26 label still produced the missing-output error. Relabeling that sample to hypothetical 1.27 produced the unsupported-version error at `RunState.from_json`, before any resume.

If we persist the omission in a new schema, I’d bump the version and keep reading existing checkpoints under their existing rules. The writer currently emits one schema version for all new saves, so this also affects ordinary checkpoints written by an upgraded worker. In a mixed deployment, upgrade readers before routing checkpoints from new writers to them. These experiments change a fixture to check the old reader. The proposed writer and its actual bytes would need a compatibility test once the format is agreed.

## Run the probes

Tested with Python 3.12.4, Windows 11, SQLite 3.45.3, `openai-agents==0.26.2`, `openai==3.65.0`, and `pydantic==2.14.4`. No provider calls, API key, or trace exporter are needed.

Run these commands from this directory. The first exits 1 with the two known restore errors. The second exits 0 after reporting the older reader’s results.

```powershell
uv run --no-project --isolated --python 3.12 --with 'openai-agents==0.26.2' --with 'openai==3.65.0' --with 'pydantic==2.14.4' python regression_probe.py
uv run --no-project --isolated --python 3.12 --with 'openai-agents==0.26.2' --with 'openai==3.65.0' --with 'pydantic==2.14.4' python old_worker_probe.py
```
