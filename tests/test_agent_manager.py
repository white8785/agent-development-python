"""Tests for agent.tui.agent_manager -- multi-agent session management."""

from __future__ import annotations

import unittest

from agent.tui.agent_manager import AgentManager, AgentSession
from agent.types import Mode


class TestAgentManagerInit(unittest.TestCase):
    def test_auto_creates_default_session(self) -> None:
        manager = AgentManager()
        self.assertEqual(len(manager.sessions), 1)
        self.assertIn("agent-1", manager.sessions)
        self.assertEqual(manager.active_name, "agent-1")

    def test_default_session_has_correct_mode(self) -> None:
        manager = AgentManager()
        session = manager.active
        self.assertIsNotNone(session)
        self.assertIsInstance(session.mode, Mode)

    def test_default_session_is_not_streaming(self) -> None:
        manager = AgentManager()
        session = manager.active
        self.assertFalse(session.is_streaming)

    def test_default_session_has_system_prompt(self) -> None:
        manager = AgentManager()
        session = manager.active
        self.assertGreater(len(session.context.system_prompt), 0)

    def test_default_session_has_tools(self) -> None:
        manager = AgentManager()
        session = manager.active
        self.assertGreater(len(session.context.tools), 0)


class TestAgentManagerCreate(unittest.TestCase):
    def test_create_new_session(self) -> None:
        manager = AgentManager()
        session = manager.create("agent-2")
        self.assertEqual(session.name, "agent-2")
        self.assertIn("agent-2", manager.sessions)

    def test_create_sets_active(self) -> None:
        manager = AgentManager()
        manager.create("agent-2")
        self.assertEqual(manager.active_name, "agent-2")

    def test_create_with_custom_model(self) -> None:
        manager = AgentManager()
        session = manager.create("custom", model="opus")
        self.assertEqual(session.model, "opus")

    def test_create_with_custom_mode(self) -> None:
        manager = AgentManager()
        session = manager.create("custom", mode=Mode.AGENT)
        self.assertEqual(session.mode, Mode.AGENT)

    def test_create_with_custom_system_prompt(self) -> None:
        manager = AgentManager()
        session = manager.create("custom", system_prompt="Be brief.")
        self.assertEqual(session.context.system_prompt, "Be brief.")

    def test_create_duplicate_name_raises(self) -> None:
        manager = AgentManager()
        with self.assertRaises(ValueError):
            manager.create("agent-1")

    def test_create_multiple_sessions(self) -> None:
        manager = AgentManager()
        manager.create("agent-2")
        manager.create("agent-3")
        self.assertEqual(len(manager.sessions), 3)
        self.assertEqual(manager.active_name, "agent-3")


class TestAgentManagerSwitch(unittest.TestCase):
    def test_switch_to_existing_session(self) -> None:
        manager = AgentManager()
        manager.create("agent-2")
        session = manager.switch("agent-1")
        self.assertEqual(session.name, "agent-1")
        self.assertEqual(manager.active_name, "agent-1")

    def test_switch_to_nonexistent_raises(self) -> None:
        manager = AgentManager()
        with self.assertRaises(KeyError):
            manager.switch("nonexistent")

    def test_switch_returns_session(self) -> None:
        manager = AgentManager()
        session = manager.switch("agent-1")
        self.assertIsInstance(session, AgentSession)


class TestAgentManagerDelete(unittest.TestCase):
    def test_delete_session(self) -> None:
        manager = AgentManager()
        manager.create("agent-2")
        manager.delete("agent-2")
        self.assertNotIn("agent-2", manager.sessions)

    def test_delete_active_switches_to_another(self) -> None:
        manager = AgentManager()
        manager.create("agent-2")
        manager.delete("agent-2")
        self.assertEqual(manager.active_name, "agent-1")

    def test_delete_only_session_sets_active_none(self) -> None:
        manager = AgentManager()
        manager.delete("agent-1")
        self.assertIsNone(manager.active_name)
        self.assertIsNone(manager.active)

    def test_delete_nonexistent_raises(self) -> None:
        manager = AgentManager()
        with self.assertRaises(KeyError):
            manager.delete("nonexistent")

    def test_delete_non_active_keeps_active(self) -> None:
        manager = AgentManager()
        manager.create("agent-2")
        manager.switch("agent-1")
        manager.delete("agent-2")
        self.assertEqual(manager.active_name, "agent-1")


class TestAgentManagerActive(unittest.TestCase):
    def test_active_returns_session(self) -> None:
        manager = AgentManager()
        session = manager.active
        self.assertIsNotNone(session)
        self.assertEqual(session.name, "agent-1")

    def test_active_returns_none_when_empty(self) -> None:
        manager = AgentManager()
        manager.delete("agent-1")
        self.assertIsNone(manager.active)


class TestAgentManagerListSessions(unittest.TestCase):
    def test_list_sessions_returns_names(self) -> None:
        manager = AgentManager()
        manager.create("agent-2")
        manager.create("agent-3")
        names = manager.list_sessions()
        self.assertEqual(names, ["agent-1", "agent-2", "agent-3"])

    def test_list_sessions_empty_after_all_deleted(self) -> None:
        manager = AgentManager()
        manager.delete("agent-1")
        self.assertEqual(manager.list_sessions(), [])


class TestAgentSession(unittest.TestCase):
    def test_session_fields(self) -> None:
        from agent.types import Context

        session = AgentSession(
            name="test",
            context=Context(),
            mode=Mode.ASK,
            model="sonnet",
        )
        self.assertEqual(session.name, "test")
        self.assertEqual(session.mode, Mode.ASK)
        self.assertEqual(session.model, "sonnet")
        self.assertFalse(session.is_streaming)

    def test_session_is_streaming_mutable(self) -> None:
        from agent.types import Context

        session = AgentSession(
            name="test",
            context=Context(),
            mode=Mode.ASK,
            model="sonnet",
        )
        session.is_streaming = True
        self.assertTrue(session.is_streaming)


if __name__ == "__main__":
    unittest.main()
