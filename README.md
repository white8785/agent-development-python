# Python Coding Agent

A pure Python implementation of a coding agent with tool use capabilities. Built with Python 3.12+, AsyncOpenAI (pointing at LiteLLM proxy), and Pydantic v2.

## Features

- **LLM Integration**: Streams completions from LiteLLM proxy using AsyncOpenAI
- **Tool Use**: Four built-in tools (Read, Write, Edit, Bash) for coding tasks
- **Session Persistence**: JSONL-based session storage for conversation history
- **Type Safety**: Full type hints with Pydantic v2 models
- **Async Architecture**: Built on asyncio with streaming support
- **Event System**: Subscribe to agent events for UI integration

## Installation

```bash
# Install dependencies with uv
uv pip install -e ".[dev]"
```

## Configuration

Configuration is loaded from environment variables (or a `.env` file):

```bash
# LiteLLM proxy configuration
LITELLM_URL=http://localhost:4000/v1
LITELLM_API_KEY=sk-1234
LITELLM_MODEL=anthropic/claude-sonnet-4.5-20250929
```

## Usage

### Basic Usage

```bash
# Start a new conversation
uv run python -m agent_dev

# Continue from the latest session
uv run python -m agent_dev --continue

# Resume a specific session
uv run python -m agent_dev --session <session-id>

# Use a different model
uv run python -m agent_dev --model openai/gpt-4o

# Set working directory
uv run python -m agent_dev --cwd /path/to/project
```

### Interactive Session

```
> list files in this directory
🔧 bash({"command": "ls"})
✓ file1.py
file2.py

[model response...]

> read file1.py
🔧 read({"file_path": "file1.py"})
✓      1  import os
     2  def main():
     3      print("Hello")

[model response...]
```

### Project-Specific Instructions

Create an `AGENTS.md` file in your working directory to provide project-specific context to the agent:

```markdown
# Project Instructions

This is a Python web app using FastAPI.

## Code Style
- Use async/await for all handlers
- Follow PEP 8
- Write docstrings for all public functions
```

## Architecture

```
agent_dev/
├── agent/           # Core agent logic
│   ├── types.py     # Pydantic models for messages, events
│   ├── stream.py    # EventStream for async event passing
│   ├── loop.py      # Main agent loop (LLM + tool execution)
│   ├── agent.py     # Agent orchestrator with pub/sub
│   └── prompt.py    # System prompt builder
├── llm/             # LLM client
│   └── client.py    # AsyncOpenAI wrapper with streaming
├── tools/           # Agent tools
│   ├── base.py      # Tool protocol and schema conversion
│   ├── read.py      # Read files
│   ├── write.py     # Write files
│   ├── edit.py      # Edit files (exact string replacement)
│   └── bash.py      # Execute shell commands
├── session/         # Session persistence
│   └── store.py     # JSONL storage for conversations
├── config.py        # Configuration via pydantic-settings
└── __main__.py      # CLI entry point
```

## Development

### Running Tests

```bash
# Run all tests
uv run pytest tests/ -v

# Run specific test file
uv run pytest tests/test_types.py -v

# Run with coverage
uv run pytest --cov=agent_dev tests/
```

### Linting

```bash
# Check code with ruff
uv run ruff check src/ tests/

# Format code
uv run ruff format src/ tests/

# Auto-fix issues
uv run ruff check --fix src/ tests/
```

## Testing with a Local LiteLLM Proxy

1. Install LiteLLM:
   ```bash
   pip install litellm
   ```

2. Start the proxy:
   ```bash
   litellm --model anthropic/claude-sonnet-4.5 --port 4000
   ```

3. Set environment variables:
   ```bash
   export LITELLM_URL=http://localhost:4000/v1
   export LITELLM_API_KEY=sk-1234
   export LITELLM_MODEL=anthropic/claude-sonnet-4.5
   ```

4. Run the agent:
   ```bash
   uv run python -m agent_dev
   ```

## Design Principles

This codebase follows Python engineering best practices:

- **DRY**: Extract shared logic only when duplication exists
- **YAGNI**: Build for today's requirements, not tomorrow's speculation
- **Type Safety**: Full type hints, no `Any` in production code
- **Explicit over Implicit**: Clear, readable code over clever one-liners
- **Error Handling**: EAFP (Easier to Ask Forgiveness than Permission)
- **Testing**: pytest with async support

See the implementation for examples of:
- Python 3.12+ generics (`class EventStream[T, R]`)
- Pydantic v2 discriminated unions
- AsyncIO patterns for streaming
- Protocol-based interfaces
- Structured logging and error chaining

## License

MIT
