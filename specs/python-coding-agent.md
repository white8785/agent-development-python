# Plan: Python Coding Agent with Textual TUI

## Context

Rewrite the TypeScript coding agent at `/Users/jrwhite/w/jrwhite/projects/agent-development/` as a pure Python project at `/Users/jrwhite/w/jrwhite/projects/agent-development-python/`. Instead of wrapping pi-agent-core, we reimplement the full agent loop (including steering/follow-up queues) from scratch. Python 3.12+, uv, src/tests layout.

## Stack

- **Runtime**: Python 3.12+, managed with uv
- **LLM**: `openai.AsyncOpenAI` pointed at existing LiteLLM proxy
- **TUI**: Textual (CSS-styled terminal UI)
- **Schemas**: Pydantic v2 for tool params, config, message types
- **Config**: pydantic-settings (env vars + CLI overrides)
- **Tests**: pytest + pytest-asyncio

## Architecture

```
Textual TUI (app.py, widgets)
  ↓ subscribe/event callbacks
Agent class (agent.py)
  ↓ runs loop
Agent loop (loop.py) — full port of pi-agent-core
  ↓ streams completions
LLM client (client.py) — AsyncOpenAI → LiteLLM proxy
  ↓ tool calls
Tools (read, write, edit, bash) — Pydantic schemas, async execute
  ↓
Session store (store.py) — JSONL persistence
```

## Project Structure

```
agent-development-python/
├── pyproject.toml
├── src/
│   └── agent_dev/
│       ├── __init__.py
│       ├── __main__.py           # CLI entry point (argparse)
│       ├── config.py             # pydantic-settings Config
│       ├── agent/
│       │   ├── __init__.py
│       │   ├── types.py          # Messages, events, state (Pydantic models)
│       │   ├── stream.py         # EventStream[T, R] (asyncio.Queue)
│       │   ├── loop.py           # Core agent loop (port of agent-loop.ts)
│       │   ├── agent.py          # Agent class (port of agent.ts)
│       │   └── prompt.py         # System prompt builder
│       ├── llm/
│       │   ├── __init__.py
│       │   └── client.py         # AsyncOpenAI wrapper, streaming, tool_call accumulation
│       ├── tools/
│       │   ├── __init__.py       # create_coding_tools(cwd) factory
│       │   ├── base.py           # Tool protocol + ToolResult + schema converter
│       │   ├── read.py
│       │   ├── write.py
│       │   ├── edit.py
│       │   └── bash.py
│       ├── session/
│       │   ├── __init__.py
│       │   └── store.py          # JSONL read/write/list/resume
│       └── tui/
│           ├── __init__.py
│           ├── app.py            # Main Textual App
│           ├── messages_widget.py
│           ├── input_widget.py
│           ├── status_bar.py
│           └── styles.tcss
└── tests/
    ├── conftest.py
    ├── test_types.py
    ├── test_stream.py
    ├── test_tools.py
    ├── test_session.py
    └── test_loop.py
```

## Key Design Decisions

### EventStream: `asyncio.Queue` + async generator

```python
class EventStream(Generic[T, R]):
    _queue: asyncio.Queue[T | _Sentinel]
    _result_future: asyncio.Future[R]

    def push(self, event: T) -> None        # producer side
    def end(self, result: R) -> None         # signal completion
    async def __aiter__(self) -> AsyncIterator[T]  # consumer side
    async def result(self) -> R
```

Loop spawns as `asyncio.create_task`, pushes events, returns stream for consumer to iterate.

### Messages: Pydantic models with role discriminator

```python
class UserMessage(BaseModel):
    role: Literal["user"] = "user"
    content: str
    timestamp: float

class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: list[TextContent | ToolCall]
    model: str
    usage: Usage
    stop_reason: StopReason
    timestamp: float

class ToolResultMessage(BaseModel):
    role: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    tool_name: str
    content: list[TextContent]
    is_error: bool
    timestamp: float

AgentMessage = UserMessage | AssistantMessage | ToolResultMessage
```

### Events: discriminated union on `type` field

10 event types matching the TS version: `agent_start`, `agent_end`, `turn_start`, `turn_end`, `message_start`, `message_update`, `message_end`, `tool_execution_start`, `tool_execution_update`, `tool_execution_end`.

### Tools: Protocol + Pydantic params

```python
class Tool(Protocol):
    name: str
    description: str
    label: str
    parameters: type[BaseModel]

    async def execute(self, tool_call_id: str, params: BaseModel, ...) -> ToolResult: ...
```

Schema generation: `tool.parameters.model_json_schema()` → OpenAI function format.

### Cancellation: `asyncio.Event`

Agent sets event on `abort()`. Loop checks between tool executions. LLM stream cancelled via task cancellation.

### TUI integration

Agent runs in Textual `@work(thread=False)` worker (shared event loop). Agent events posted to Textual message bus via `self.post_message()`.

## Implementation Steps

### Phase 1: Foundation (types, stream, config)

1. **pyproject.toml** — uv init, deps: `openai`, `pydantic`, `pydantic-settings`, `textual`; dev: `pytest`, `pytest-asyncio`, `ruff`
2. **agent/types.py** — All Pydantic models: content types, messages, events, state, tool result
3. **agent/stream.py** — `EventStream[T, R]` with asyncio.Queue
4. **config.py** — `Config(BaseSettings)` with LITELLM_URL, LITELLM_API_KEY, LITELLM_MODEL, cwd, thinking_level, continue_session

### Phase 2: Tools

5. **tools/base.py** — `Tool` Protocol, `ToolResult` dataclass, `tool_to_openai_schema()` converter
6. **tools/read.py** — Read file with offset/limit, line numbers, truncation
7. **tools/write.py** — Write file, create parent dirs
8. **tools/edit.py** — Find exact string, replace, error on not-found or ambiguous
9. **tools/bash.py** — `asyncio.create_subprocess_shell`, timeout, output truncation, process group kill
10. **tools/__init__.py** — `create_coding_tools(cwd)` factory

### Phase 3: LLM Client

11. **llm/client.py** — `LLMClient` wrapping `AsyncOpenAI`. `stream_completion()` async generator that:
    - Builds OpenAI request (system prompt, messages, tools)
    - Iterates streaming chunks
    - Accumulates tool_calls across deltas (indexed by `tool_calls[i]`)
    - Yields our `AssistantMessageEvent` types (start, text_delta, toolcall_start/delta/end, done, error)

### Phase 4: Agent Loop + Agent Class

12. **agent/loop.py** — Full port of pi-agent-core loop:
    - `agent_loop(prompts, context, config)` → `EventStream`
    - `agent_loop_continue(context, config)` → `EventStream`
    - Inner helper: `stream_assistant_response()` — transform context, call LLM, yield events
    - Inner helper: `execute_tool_calls()` — sequential execution, steering check after each
    - Inner helper: `skip_tool_call()` — error result for skipped tools
    - Two nested loops: outer (follow-up), inner (tools + steering)

13. **agent/agent.py** — `Agent` class:
    - `subscribe(fn)` / `_emit(event)` — pub/sub
    - `prompt(text)` / `continue_()` — entry points
    - `steer(msg)` / `follow_up(msg)` — queue management
    - `abort()` — sets cancel event
    - `_run_loop()` — orchestrator that creates EventStream, iterates events, updates state
    - `_dequeue_steering_messages()` / `_dequeue_follow_up_messages()` — respect one-at-a-time vs all mode

14. **agent/prompt.py** — Base system prompt + optional AGENTS.md from cwd

### Phase 5: Session Store

15. **session/store.py** — `SessionStore` class: save/load/list/latest/new_id. JSONL format with meta header line.

### Phase 6: TUI

16. **tui/styles.tcss** — Textual CSS layout (vertical: messages flex-grow, input fixed, status bar fixed)
17. **tui/status_bar.py** — Model name, cwd (truncated), token counts, streaming indicator
18. **tui/messages_widget.py** — Scrollable message history with Rich markup. User (blue `>`), assistant (text + tool calls), tool results (green check / red cross). Streaming text with cursor.
19. **tui/input_widget.py** — Text input, Enter to submit, disabled during streaming shows "Press Escape to abort"
20. **tui/app.py** — Main App: compose layout, `on_mount` init, `@work` for prompt execution, event handler updates widgets, key bindings (Escape=abort, Ctrl+C=quit), session save after each prompt

### Phase 7: Entry Point

21. **__main__.py** — argparse for --continue, --model, --cwd, --thinking, --help. Merge with Config. `AgentApp(config).run()`.

## Pi-agent-core Loop Details (Reference)

The loop we're porting has two nested levels:

**Outer loop**: Continues while follow-up messages arrive
**Inner loop**: Process tool calls + steering messages
- If pending (steering/follow-up) messages exist, inject before next LLM call
- Stream assistant response via LLM
- If error/aborted, emit turn_end + agent_end, return
- Extract tool calls from assistant message
- If tool calls exist, execute them SEQUENTIALLY (checking for steering after each)
- Emit turn_end
- Poll for new steering messages

Key behaviors:
- Tools execute sequentially (not parallel) with steering check after each
- Steering skips remaining tools and creates "skipped" error results
- `convertToLlm` filters to user/assistant/toolResult before each LLM call
- `transformContext` applied before convertToLlm for context pruning
- Partial messages during streaming tracked separately from finalized messages
- Two dequeue modes: "one-at-a-time" and "all"

## Dependencies

```toml
[project]
requires-python = ">=3.12"
dependencies = [
    "openai>=1.60.0",
    "pydantic>=2.10.0",
    "pydantic-settings>=2.7.0",
    "textual>=1.0.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.24",
    "ruff>=0.9.0",
]

[project.scripts]
agent-dev = "agent_dev.__main__:main"
```

## Verification

1. **Lint**: `ruff check src/ tests/` passes clean
2. **Unit tests**: `pytest -v` — types serialize/deserialize, EventStream push/iterate/result, tools work against temp dirs, session roundtrip
3. **LLM integration**: Send "list files in current directory" → agent calls bash tool → displays results
4. **Streaming**: Text appears incrementally in TUI
5. **Tool display**: Tool calls show name, args, and result
6. **Session persistence**: Quit and restart with `--continue` — previous conversation loads
7. **Abort**: Press Escape during generation — stops cleanly
8. **Steering**: Queue a message while tools execute — remaining tools skipped, new message processed
9. **Model switching**: `--model openai/gpt-4o` uses different LiteLLM route

