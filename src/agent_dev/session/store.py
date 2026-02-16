"""Session storage for persisting conversation history."""

import json
import time
import uuid
from pathlib import Path

from agent_dev.agent.types import AgentMessage, AssistantMessage, ToolResultMessage, UserMessage


class SessionStore:
    """Manages session persistence using JSONL format.

    Each session is stored in a separate file with:
    - Line 1: Metadata (session_id, created_at, model)
    - Lines 2+: Messages (one per line)
    """

    def __init__(self, session_dir: Path) -> None:
        """Initialize the session store.

        Args:
            session_dir: Directory for storing session files
        """
        self.session_dir = session_dir
        self.session_dir.mkdir(parents=True, exist_ok=True)

    def new_session_id(self) -> str:
        """Generate a new session ID.

        Returns:
            A unique session ID
        """
        return str(uuid.uuid4())

    def save(
        self,
        session_id: str,
        messages: list[AgentMessage],
        model: str | None = None,
    ) -> None:
        """Save a session to disk.

        Args:
            session_id: Session identifier
            messages: Conversation messages
            model: Model name (optional)
        """
        session_file = self.session_dir / f"{session_id}.jsonl"

        # Write metadata header
        metadata = {
            "session_id": session_id,
            "created_at": time.time(),
            "model": model,
            "message_count": len(messages),
        }

        with session_file.open("w", encoding="utf-8") as f:
            # Write metadata
            f.write(json.dumps(metadata) + "\n")

            # Write messages
            for msg in messages:
                # Convert to dict using Pydantic
                msg_dict = msg.model_dump(mode="json")
                f.write(json.dumps(msg_dict) + "\n")

    def load(self, session_id: str) -> tuple[dict, list[AgentMessage]]:
        """Load a session from disk.

        Args:
            session_id: Session identifier

        Returns:
            Tuple of (metadata, messages)

        Raises:
            FileNotFoundError: If session does not exist
        """
        session_file = self.session_dir / f"{session_id}.jsonl"

        if not session_file.exists():
            raise FileNotFoundError(f"Session not found: {session_id}")

        messages = []
        metadata = {}

        with session_file.open(encoding="utf-8") as f:
            lines = f.readlines()

            if not lines:
                raise ValueError(f"Empty session file: {session_id}")

            # Parse metadata (first line)
            metadata = json.loads(lines[0])

            # Parse messages (remaining lines)
            for line in lines[1:]:
                if not line.strip():
                    continue

                msg_dict = json.loads(line)

                # Reconstruct message based on role
                if msg_dict["role"] == "user":
                    messages.append(UserMessage.model_validate(msg_dict))
                elif msg_dict["role"] == "assistant":
                    messages.append(AssistantMessage.model_validate(msg_dict))
                elif msg_dict["role"] == "tool_result":
                    messages.append(ToolResultMessage.model_validate(msg_dict))

        return metadata, messages

    def list_sessions(self) -> list[tuple[str, dict]]:
        """List all sessions.

        Returns:
            List of (session_id, metadata) tuples sorted by creation time
        """
        sessions = []

        for session_file in self.session_dir.glob("*.jsonl"):
            session_id = session_file.stem

            try:
                # Read just the metadata line
                with session_file.open(encoding="utf-8") as f:
                    metadata = json.loads(f.readline())
                    sessions.append((session_id, metadata))
            except (json.JSONDecodeError, OSError):
                # Skip corrupted files
                continue

        # Sort by creation time (newest first)
        sessions.sort(key=lambda x: x[1].get("created_at", 0), reverse=True)

        return sessions

    def latest_session_id(self) -> str | None:
        """Get the most recent session ID.

        Returns:
            Session ID or None if no sessions exist
        """
        sessions = self.list_sessions()
        if sessions:
            return sessions[0][0]
        return None

    def delete(self, session_id: str) -> None:
        """Delete a session.

        Args:
            session_id: Session identifier
        """
        session_file = self.session_dir / f"{session_id}.jsonl"
        if session_file.exists():
            session_file.unlink()
