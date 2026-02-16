"""Tests for EventStream."""

import asyncio

import pytest

from agent_dev.agent.stream import EventStream


@pytest.mark.asyncio
async def test_event_stream_basic() -> None:
    """Test basic EventStream push and iteration."""
    stream: EventStream[str, int] = EventStream()

    # Producer task
    async def producer() -> int:
        stream.push("event1")
        stream.push("event2")
        stream.push("event3")
        stream.end(42)
        return 42

    # Start producer
    _task = asyncio.create_task(producer())  # noqa: RUF006

    # Consume events
    events = []
    async for event in stream:
        events.append(event)

    # Get result
    result = await stream.result()

    assert events == ["event1", "event2", "event3"]
    assert result == 42


@pytest.mark.asyncio
async def test_event_stream_with_error() -> None:
    """Test EventStream with error."""
    stream: EventStream[str, int] = EventStream()

    # Producer task that fails
    async def producer() -> int:
        stream.push("event1")
        stream.end_with_error(ValueError("test error"))
        return 0

    # Start producer
    _task = asyncio.create_task(producer())  # noqa: RUF006

    # Consume events
    events = []
    async for event in stream:
        events.append(event)

    # Get result should raise
    with pytest.raises(ValueError, match="test error"):
        await stream.result()


@pytest.mark.asyncio
async def test_event_stream_result_before_iteration() -> None:
    """Test getting result before iteration completes."""
    stream: EventStream[str, str] = EventStream()

    # Producer
    async def producer() -> str:
        await asyncio.sleep(0.1)
        stream.push("event1")
        stream.end("done")
        return "done"

    # Start producer
    _task = asyncio.create_task(producer())  # noqa: RUF006

    # Get result (should wait for end)
    result = await stream.result()
    assert result == "done"

    # Can still iterate - events remain in queue
    events = []
    async for event in stream:
        events.append(event)

    # Events are still available after getting result
    assert events == ["event1"]
