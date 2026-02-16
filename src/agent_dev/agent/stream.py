"""Event stream implementation for agent loop communication.

EventStream provides a queue-based mechanism for producer-consumer communication
with async iteration support and a final result value.
"""

import asyncio
from collections.abc import AsyncIterator


class _Sentinel:
    """Sentinel value to signal end of stream."""


_END = _Sentinel()


class EventStream[T, R]:
    """Async event stream with queue-based events and a final result.

    Producer side:
        stream.push(event)  # Add events to the queue
        stream.end(result)  # Signal completion and set result

    Consumer side:
        async for event in stream:  # Iterate over events
            handle(event)
        result = await stream.result()  # Get final result
    """

    def __init__(self) -> None:
        """Initialize the event stream."""
        self._queue: asyncio.Queue[T | _Sentinel] = asyncio.Queue()
        self._result_future: asyncio.Future[R] = asyncio.Future()

    def push(self, event: T) -> None:
        """Push an event to the stream (non-blocking).

        Args:
            event: The event to push
        """
        self._queue.put_nowait(event)

    def end(self, result: R) -> None:
        """Signal end of stream and set the final result.

        Args:
            result: The final result value
        """
        self._queue.put_nowait(_END)  # type: ignore[arg-type]
        if not self._result_future.done():
            self._result_future.set_result(result)

    def end_with_error(self, error: Exception) -> None:
        """Signal end of stream with an error.

        Args:
            error: The exception that caused the stream to end
        """
        self._queue.put_nowait(_END)  # type: ignore[arg-type]
        if not self._result_future.done():
            self._result_future.set_exception(error)

    async def result(self) -> R:
        """Wait for and return the final result.

        Returns:
            The result value set by end()

        Raises:
            Exception: If end_with_error() was called
        """
        return await self._result_future

    def __aiter__(self) -> AsyncIterator[T]:
        """Return async iterator over events."""
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[T]:
        """Async generator that yields events until sentinel is reached."""
        while True:
            item = await self._queue.get()
            if isinstance(item, _Sentinel):
                break
            yield item  # type: ignore[misc]
