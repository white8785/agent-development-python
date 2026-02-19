# agent-pi

Python agent with a Textual TUI for multi-agent operations. Inspired by [pi-mono](https://github.com/badlogic/pi-mono). Uses a LiteLLM proxy (OpenAI-compatible API) as the LLM backend.

## Quick Start

```bash
cd /Users/jrwhite/w/jrwhite/projects/agent-pi-python

export LITELLM_API_KEY=<your-key>
export LITELLM_BASE_URL=http://llm.poolpartylabs.com/v1
export MODEL=sonnet                    # or: sonnet-4, opus, haiku, kimi-k2.5
export MODE=ask                        # ask (read-only) | agent (full access)

uv run python -m agent
```

## Project Structure

```
src/agent/
  types.py              # Pydantic models: Message, ToolCall, Events, Context, Mode
  stream.py             # AsyncOpenAI -> AssistantMessageEvent async generator
  loop.py               # Agent loop: stream -> tool calls -> loop
  tools.py              # Built-in tools + get_tools_for_mode()
  __main__.py            # Entry point (launches TUI)
  tui/
    __init__.py          # Exports AgentApp, main()
    app.py               # Main Textual App: layout, keybindings, @work agent loop
    agent_manager.py     # AgentSession dataclass + AgentManager (multi-agent)
    chat.py              # ChatPanel: RichLog-based streaming conversation view
    input_bar.py         # InputBar: TextArea + mode/model status labels
    sidebar.py           # Sidebar: agent list (Tree) + file browser (DirectoryTree)
    detail.py            # DetailPanel: file preview with syntax highlighting
    styles.tcss          # Textual CSS layout
tests/
  test_types.py          # Message, event, and tool type tests
  test_stream.py         # Stream message building and stop-reason mapping
  test_loop.py           # Agent loop with mock stream functions
  test_tools.py          # All 4 built-in tools
  test_mode.py           # Mode enforcement at filtering and execution layers
  test_agent_manager.py  # Multi-agent session management
```

## Architecture

### Agent Loop (core engine)

```
User prompt
  -> agent_loop()                       # loop.py
    -> stream_completion()              # stream.py (AsyncOpenAI -> LiteLLM proxy)
      -> yields AssistantMessageEvent   # text_delta, toolcall_end, done, error
    -> if tool calls: execute tools sequentially
      -> validate args (jsonschema)
      -> call tool.execute()
      -> push ToolResultMessage to context
      -> loop back to stream_completion()
    -> if no tool calls: exit
  -> yields AgentEvent stream to caller (TUI, tests)
```

### TUI Layout

```
+---------------+------------------------------+------------------+
|  Sidebar      |  Chat Panel                  |  Detail Panel    |
|               |                              |  (hidden by      |
|  [Agents tab] |  you> prompt text            |   default,       |
|  > agent-1 *  |                              |   ctrl+d toggle) |
|  > agent-2    |  assistant> streaming...     |                  |
|               |                              |  File preview    |
|  [Files tab]  |  [tool] read_file(path=...)  |  with syntax     |
|  > src/       |  [result] file contents...   |  highlighting    |
|  > tests/     |                              |                  |
+---------------+------------------------------+------------------+
|  Input: type message here...                   [ask] [sonnet]   |
+-----------------------------------------------------------------+
```

### TUI Components

| Component | File | Role |
|-----------|------|------|
| `AgentApp` | `tui/app.py` | Main app: composes layout, handles keybindings, runs `@work` agent loop worker |
| `AgentManager` | `tui/agent_manager.py` | Manages multiple `AgentSession` instances (create/switch/delete) |
| `ChatPanel` | `tui/chat.py` | RichLog-based conversation view with streaming text, tool calls, errors |
| `InputBar` | `tui/input_bar.py` | TextArea with mode/model status labels, posts `Submitted` on Enter |
| `Sidebar` | `tui/sidebar.py` | Tabbed: agent list (Tree) + file browser (DirectoryTree) |
| `DetailPanel` | `tui/detail.py` | File preview with syntax highlighting, tool output viewer |

### Key Bindings

| Key | Action |
|-----|--------|
| `ctrl+n` | New agent session |
| `ctrl+w` | Close current agent |
| `ctrl+b` | Toggle sidebar |
| `ctrl+d` | Toggle detail panel |
| `ctrl+m` | Toggle mode (ask/agent) |
| `escape` | Abort current stream |
| `enter` | Send message |

### Multi-Agent Sessions

Each agent is an `AgentSession` dataclass:
- `name` — user-visible label (e.g., "agent-1")
- `context` — independent `Context` with its own message history and tools
- `mode` — `ASK` or `AGENT` (independent per session)
- `model` — LLM model name (independent per session)
- `is_streaming` — whether the agent is currently processing

`AgentManager` auto-creates a default "agent-1" on startup. Create more with `ctrl+n`.

### Event Flow (TUI integration)

```
User types in InputBar -> posts InputBar.Submitted
  -> AgentApp.on_input_bar_submitted()
    -> launches @work(exclusive=True) async worker
      -> iterates agent_loop() async generator
      -> match/case on AgentEvent type:
          MessageDelta  -> chat.append_text_delta()
          ToolExecStart -> chat.append_tool_call()
          ToolExecEnd   -> chat.append_tool_result() + detail.show_file()
          TurnEnd       -> chat.end_assistant_message()
```

Sidebar events:
- `Sidebar.AgentSelected` -> switch session, reload chat history
- `Sidebar.FileSelected` -> show file preview in detail panel

### Key Types

- **Messages**: `UserMessage`, `AssistantMessage`, `ToolResultMessage` (discriminated by `role`)
- **Content blocks**: `TextContent`, `ToolCall` inside AssistantMessage
- **Stream events**: `StreamStart`, `StreamTextDelta`, `StreamToolCallEnd`, `StreamDone`, `StreamError`
- **Agent events**: `AgentStart/End`, `TurnStart/End`, `MessageStart/Delta/End`, `ToolExecutionStart/End`
- **`Tool`**: Pydantic model with JSON Schema `parameters`, async `execute` callable, `read_only` flag
- **`Mode`**: StrEnum — `ASK` (read-only) or `AGENT` (full access)
- **`StreamFn`**: `Callable[[str, Context, str, str], AsyncIterator[AssistantMessageEvent]]` — injectable for testing

### Safety Modes

Two modes with defense-in-depth enforcement:

| Mode    | Tools Available              | Default |
|---------|------------------------------|---------|
| `ask`   | `read_file`, `list_files`    | Yes     |
| `agent` | All tools (+ write, command) | No      |

Enforcement at two layers:
1. `get_tools_for_mode()` filters the tool list sent to the LLM
2. `_execute_tool_call()` rejects non-read-only tools in ask mode even if the LLM requests them

Toggle at runtime with `ctrl+m`.

### Built-in Tools

| Tool          | read_only | Description                        |
|---------------|-----------|-------------------------------------|
| `read_file`   | Yes       | Read file contents                  |
| `list_files`  | Yes       | Glob files in a directory           |
| `write_file`  | No        | Write content to file               |
| `run_command` | No        | Shell command with timeout (120s)   |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LITELLM_API_KEY` | (required) | API key for the LiteLLM proxy |
| `LITELLM_BASE_URL` | `http://llm.poolpartylabs.com/v1` | LiteLLM proxy URL |
| `MODEL` | `sonnet` | Model name (proxy-specific) |
| `MODE` | `ask` | Initial safety mode: `ask` or `agent` |

Available models on poolpartylabs proxy: `claude-haiku`, `claude-opus`, `claude-sonnet`, `claude-sonnet-4`, `haiku`, `kimi`, `kimi-k2.5`, `opus`, `sonnet`, `sonnet-4`

## Development

```bash
uv run pytest -v              # 101 tests
uv run ruff check src/        # lint
uv run ruff format src/       # format
uv run textual run agent.tui  # dev mode with hot reload
```

## Dependencies

- Python >= 3.13
- `openai` — AsyncOpenAI client pointed at LiteLLM proxy
- `pydantic` — type models
- `jsonschema` — tool argument validation
- `textual[syntax]` — TUI framework with syntax highlighting
- Dev: `pytest`, `ruff`, `textual-dev`

## Reference: pi-mono

The upstream TypeScript monorepo is cloned at `./pi-mono/`. Key packages:

| pi-mono Package              | Maps To          |
|------------------------------|------------------|
| `@mariozechner/pi-ai`       | `stream.py`      |
| `@mariozechner/pi-agent-core`| `loop.py`       |
| Agent types & events         | `types.py`       |

---

## Roadmap

Features to implement across future sessions, in priority order.

### 1. Abort (Small)
Ctrl+C / Escape cancels the current LLM stream mid-response. The TUI already has `escape` -> `action_abort()` which cancels the Textual worker. Need to also thread an abort signal through `stream_completion()` (the OpenAI SDK supports `signal` on streaming calls) so the HTTP connection is actually cancelled, not just ignored.

### 2. System Prompt from File (Small)
Load system prompt from `AGENT.md` or `.agent` file in the current working directory, falling back to the hardcoded default in `agent_manager.py`. Check for the file at session creation time. This enables per-project agent behavior without env vars.

### 3. Better Tools (Medium)
Add three new tools:
- **`edit_file`**: Patch-based file editing — takes `path`, `old_string`, `new_string`. Fails if `old_string` is not found or not unique. Marked `read_only=False`.
- **`search_files`**: Recursive grep — takes `pattern`, `path`, optional `glob` filter. Returns matching lines with file paths and line numbers. Marked `read_only=True`.
- **`think`**: Scratchpad tool — takes `thought` string, returns it back. Lets the LLM reason step-by-step without side effects. Marked `read_only=True`.

### 4. Session Persistence (Medium)
Save and resume conversations as JSONL files. Each line is a JSON-serialized `Message`. Store in `~/.agent-pi/sessions/` with timestamp-based filenames. Add TUI commands or keybindings for save/load/list. The `Context` should be serializable/deserializable with `model_dump_json()` / `model_validate_json()`.

### 5. Context Management (Medium)
Truncate or summarize when approaching token limits. Add a `transform_context` hook to the agent loop (matching pi-mono's design). Implement a simple strategy: count tokens approximately (chars/4), and when over threshold, drop the oldest messages while preserving the system prompt and last N turns. Later: use the LLM to summarize dropped context.

### 6. Streaming Tool Output (Small)
Show tool results as they execute, not just after. Add an `on_update` callback to `Tool.execute()` (matching pi-mono's `AgentToolUpdateCallback`). The loop yields `ToolExecutionUpdate` events. The TUI shows partial output in the chat panel. Useful for `run_command` showing stdout in real-time.

### 7. Thinking/Reasoning (Small)
Pass a `reasoning` level to the LLM for harder tasks. Add a `thinking_level` field to the agent loop config. Map levels (`off`, `minimal`, `low`, `medium`, `high`) to provider-specific parameters. For LiteLLM/OpenAI-compat, this maps to `reasoning_effort`. Add a keybinding or command to change level per session.

### 8. Steering (Medium)
Interrupt the agent mid-tool-execution with new instructions. Add a `steering_queue` to the agent loop. When a steering message arrives during tool execution, skip remaining tool calls (return error results) and inject the steering message before the next LLM call. Requires async queue checked between tool executions. Matches pi-mono's `getSteeringMessages()` pattern.

### 9. Follow-ups (Small)
Queue messages to run after the agent finishes. Add a `follow_up_queue` checked at the end of the agent loop's outer iteration. If follow-ups exist, inject them and continue looping. Matches pi-mono's outer loop pattern.

### 10. Multi-turn Tool Approval (Medium)
Ask the user before running dangerous tools. Add an `approval_required` flag to `Tool` (like `read_only` but for interactive confirmation). In the loop, before executing a tool with `approval_required=True`, yield a new `ToolApprovalRequired` event. The TUI shows a confirmation dialog (Textual ModalScreen). If denied, return an error `ToolResultMessage`. Only relevant in `agent` mode.

### 11. Cost/Token Tracking (Small)
Track usage per turn and cumulative across the session. Parse `usage` from the OpenAI streaming response (the final chunk with `stream_options: include_usage`). Add `input_tokens`, `output_tokens` fields to `AssistantMessage`. Add cumulative counters to `AgentSession`. Display in the TUI status bar or footer.

### 12. File Diffs in Detail Panel (Medium)
When `write_file` or `edit_file` tools execute, show a before/after diff in the DetailPanel. Use Python's `difflib` to generate unified diffs. Render with Rich `Syntax` using the `diff` lexer for color-coded display.

### 13. Task Tracking Per Agent (Medium)
Add a task list widget (DataTable) in the sidebar or as a new tab. Each agent session tracks tasks: tool calls in progress, completed, failed. Display status with timing info. Useful for monitoring long-running multi-agent operations.
