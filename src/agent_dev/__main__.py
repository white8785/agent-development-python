"""CLI entry point for the agent."""

# ruff: noqa: T201  # print() is acceptable in CLI

import argparse
import asyncio
import sys
from pathlib import Path

from agent_dev.agent.agent import Agent
from agent_dev.agent.types import (
    AgentEvent,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
)
from agent_dev.config import Config
from agent_dev.session.store import SessionStore


def print_event(event: AgentEvent) -> None:
    """Print an agent event to the console.

    Args:
        event: Event to print
    """
    if isinstance(event, MessageStartEvent):
        print(f"\n[{event.model}]", flush=True)
    elif isinstance(event, MessageUpdateEvent):
        if event.delta_type == "text" and event.text:
            print(event.text, end="", flush=True)
    elif isinstance(event, MessageEndEvent):
        print()  # Newline after message
    elif isinstance(event, ToolExecutionStartEvent):
        print(f"\n🔧 {event.tool_name}({event.arguments[:50]}...)", flush=True)
    elif isinstance(event, ToolExecutionEndEvent):
        if event.result.is_error:
            print(f"❌ Error: {event.result.text_content()[:100]}", flush=True)
        else:
            print(f"✓ {event.result.text_content()[:100]}", flush=True)


async def run_interactive(config: Config) -> None:
    """Run the agent in interactive mode.

    Args:
        config: Agent configuration
    """
    # Create agent
    agent = Agent(config)

    # Subscribe to events
    agent.subscribe(print_event)

    # Create session store
    store = SessionStore(config.session_dir)

    # Load existing session if requested
    if config.continue_session:
        session_id = config.session_id
        if session_id is None:
            session_id = store.latest_session_id()

        if session_id:
            print(f"Continuing session: {session_id}")
            try:
                _metadata, messages = store.load(session_id)
                agent.load_messages(messages)
                print(f"Loaded {len(messages)} messages from session")
            except FileNotFoundError:
                print(f"Session not found: {session_id}")
                sys.exit(1)
        else:
            print("No previous session found")
            session_id = store.new_session_id()
    else:
        session_id = store.new_session_id()
        print(f"Starting new session: {session_id}")

    print(f"Working directory: {config.cwd}")
    print("Type your message (or 'quit' to exit)\n")

    # Interactive loop
    while True:
        try:
            # Get user input
            user_input = input("> ")

            if not user_input.strip():
                continue

            if user_input.strip().lower() in {"quit", "exit", "q"}:
                break

            # Process prompt
            await agent.prompt(user_input)

            # Save session
            messages = agent.get_messages()
            store.save(session_id, messages, model=config.litellm_model)

        except KeyboardInterrupt:
            print("\nInterrupted")
            break
        except EOFError:
            print("\nEOF")
            break

    print("\nGoodbye!")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Python coding agent")

    parser.add_argument(
        "--continue",
        dest="continue_session",
        action="store_true",
        help="Continue from the latest session",
    )
    parser.add_argument(
        "--session",
        dest="session_id",
        help="Specific session ID to resume",
    )
    parser.add_argument(
        "--model",
        dest="litellm_model",
        help="Model to use (default from env or config)",
    )
    parser.add_argument(
        "--cwd",
        type=Path,
        help="Working directory (default: current directory)",
    )
    parser.add_argument(
        "--thinking",
        dest="thinking_level",
        choices=["none", "low", "medium", "high"],
        help="Extended thinking level",
    )

    args = parser.parse_args()

    # Build config from environment and CLI args
    config_dict = {}
    if args.litellm_model:
        config_dict["litellm_model"] = args.litellm_model
    if args.cwd:
        config_dict["cwd"] = args.cwd
    if args.thinking_level:
        config_dict["thinking_level"] = args.thinking_level
    if args.continue_session:
        config_dict["continue_session"] = True
    if args.session_id:
        config_dict["session_id"] = args.session_id

    config = Config(**config_dict)

    # Run interactive mode
    try:
        asyncio.run(run_interactive(config))
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
