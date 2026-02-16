"""Agent class for managing agent execution and state."""

import contextlib
from collections.abc import Callable
from typing import Any

from agent_dev.agent.loop import agent_loop, agent_loop_continue
from agent_dev.agent.prompt import build_system_prompt
from agent_dev.agent.types import AgentEvent, AgentMessage, AgentState
from agent_dev.config import Config
from agent_dev.tools import create_coding_tools


class Agent:
    """Agent that orchestrates LLM interactions and tool executions.

    The Agent manages state, event subscriptions, and provides entry points
    for prompting and continuing conversations.
    """

    def __init__(self, config: Config) -> None:
        """Initialize the agent.

        Args:
            config: Agent configuration
        """
        self.config = config
        self.state = AgentState(current_model=config.litellm_model)
        self.tools = create_coding_tools(config.cwd)
        self.system_prompt = build_system_prompt(config.cwd)
        self._subscribers: list[Callable[[AgentEvent], Any]] = []

    def subscribe(self, callback: Callable[[AgentEvent], Any]) -> None:
        """Subscribe to agent events.

        Args:
            callback: Function to call for each event
        """
        self._subscribers.append(callback)

    def _emit(self, event: AgentEvent) -> None:
        """Emit an event to all subscribers.

        Args:
            event: Event to emit
        """
        for callback in self._subscribers:
            # Swallow subscriber errors to avoid breaking the agent
            with contextlib.suppress(Exception):
                callback(event)

    async def prompt(self, user_input: str) -> list[AgentMessage]:
        """Process a user prompt and run the agent loop.

        Args:
            user_input: User's message

        Returns:
            Final conversation messages
        """
        # Start agent loop
        stream = await agent_loop(
            user_prompt=user_input,
            config=self.config,
            tools=self.tools,
            system_prompt=self.system_prompt,
        )

        # Iterate events and emit to subscribers
        async for event in stream:
            self._emit(event)

        # Get final messages
        messages = await stream.result()

        # Update state
        self.state.messages.extend(messages)

        return messages

    async def continue_conversation(self) -> list[AgentMessage]:
        """Continue the conversation from the current state.

        Returns:
            Final conversation messages
        """
        # Start agent loop from current messages
        stream = await agent_loop_continue(
            messages=self.state.messages,
            config=self.config,
            tools=self.tools,
            system_prompt=self.system_prompt,
        )

        # Iterate events and emit to subscribers
        async for event in stream:
            self._emit(event)

        # Get final messages
        messages = await stream.result()

        # Update state with new messages
        # Note: messages from continue include the full history
        # so we replace rather than extend
        self.state.messages = messages

        return messages

    def load_messages(self, messages: list[AgentMessage]) -> None:
        """Load messages into the agent state.

        Args:
            messages: Messages to load
        """
        self.state.messages = list(messages)

    def get_messages(self) -> list[AgentMessage]:
        """Get current conversation messages.

        Returns:
            List of messages
        """
        return list(self.state.messages)

    def clear(self) -> None:
        """Clear the agent state."""
        self.state = AgentState(current_model=self.config.litellm_model)
