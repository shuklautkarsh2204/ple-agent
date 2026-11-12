"""Start the PLE WebSocket server on the evaluator-provided port."""

import harness
import taskbridge


if __name__ == "__main__":
    taskbridge.run(harness.solve)
