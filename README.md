# PLE Agent

This is an independent PLE submission entry. The WebSocket transport is
adapted directly from the official `sample_submissions/taskbridge.py`.

The current milestone verifies task initialization and the evaluator protocol.
It does **not** implement an autonomous reasoning or tool-selection loop, so
`harness.solve()` reports that work is not yet performed rather than claiming
to have completed a task. `ModelClient` is a small adapter around the
evaluator-provided OpenAI-compatible endpoint; the future loop will decide
when to call it.

The model is selected in `submission.yaml`. The evaluator injects its endpoint
and credentials through environment variables; this repository contains no
credentials.

## Local checks

From the official PLE repository, with Docker, `uv`, the model proxy and its
configuration available:

```bash
cd /workspaces/ple
uv run python -m kit validate /workspaces/ple-agent
uv run python -m kit check /workspaces/ple-agent
```

To run the server locally (the current handler reports that task execution is
not implemented yet):

```bash
cd /workspaces/ple-agent
python3 -m venv .venv
.venv/bin/pip install -e .
PORT=8765 .venv/bin/python serve.py
```

Run the focused protocol tests with the project's dependencies installed:

```bash
cd /workspaces/ple-agent
python -m unittest discover -s /workspaces/ple-agent/tests -v
```
