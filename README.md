# PLE Agent

This is an independent PLE submission entry. The WebSocket transport is
adapted directly from the official `sample_submissions/taskbridge.py`.

The harness runs a single-model engineering loop with shell, file-read, and
file-write tools. It preserves tool-call history, reports model usage, bounds
tool output and iteration counts, and reserves task time for a final summary.
The model is accessed through the evaluator-provided OpenAI-compatible endpoint.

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

To run the server locally, provide the evaluator-compatible model environment
variables (`MODEL_NAME`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY`):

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
