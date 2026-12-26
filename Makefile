.PHONY: install playground ambient web-ui test lint generate-traces grade

HOST ?= 127.0.0.1
PORT ?= 8080
WEB_UI_PORT ?= 8000

EVAL_DATASET ?= tests/eval/datasets/basic-dataset.json
TRACES_FILE ?= artifacts/traces/generated_traces.json
EVAL_CONFIG ?= tests/eval/eval_config.yaml
GRADE_RESULTS_DIR ?= artifacts/grade_results

# Install all project and dev dependencies into the local uv environment
install:
	@command -v uv >/dev/null 2>&1 || { echo "uv is not installed. Install it from https://docs.astral.sh/uv/"; exit 1; }
	uv sync

# Run the ambient Pub/Sub event-driven FastAPI service on port 8080
playground:
	uv run uvicorn app.fast_api_app:app --host $(HOST) --port $(PORT)

# Alias for playground
ambient: playground

# Launch the interactive ADK 2.0 Web UI on port 8000
web-ui:
	uv run adk web --host $(HOST) --port $(WEB_UI_PORT) --reload_agents .

# Generate local ADK workflow traces with automated HITL decisions
generate-traces:
	uv run python tests/eval/generate_traces.py --dataset $(EVAL_DATASET) --output $(TRACES_FILE)

# Grade generated traces with agents-cli eval grade and custom LLM-as-judge metrics
grade:
	agents-cli eval grade --traces $(TRACES_FILE) --config $(EVAL_CONFIG) --output $(GRADE_RESULTS_DIR)

# Run deterministic unit tests for the workflow graph, security controls, and ambient server
test:
	uv run pytest tests/unit -v

# Run code quality checks
lint:
	uv run ruff check expense_agent app tests
