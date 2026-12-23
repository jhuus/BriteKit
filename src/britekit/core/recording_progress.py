"""Keep terminal diagnostics below the recording progress bar."""

from contextlib import ExitStack, contextmanager
import logging
import sys
from typing import Callable, Iterator, Optional

from rich.console import Console, RenderableType
from rich.progress import (
    BarColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.text import Text


class _Messages:
    """StreamHandler writes each formatted record in one call."""

    def __init__(self) -> None:
        self.records: list[str] = []

    def write(self, message: str) -> int:
        self.records.append(message.removesuffix("\n"))
        return len(message)

    def flush(self) -> None:
        pass


class RecordingProgress(Progress):
    def __init__(self, *args, **kwargs):
        self.messages = _Messages()
        self._running = False
        super().__init__(*args, **kwargs)

    def get_renderables(self) -> Iterator[RenderableType]:
        yield from super().get_renderables()
        # Rich renders once more after stopping, with vertical overflow enabled.
        records = self.messages.records
        for message in records[-5:] if self._running else records:
            yield Text(message)

    @contextmanager
    def displaying(self) -> Iterator[None]:
        with ExitStack() as stack:
            if self.console.file is sys.stderr:
                # Logging retained the original stderr before Rich redirected it.
                for handler in logging.getLogger().handlers:
                    if (
                        type(handler) is logging.StreamHandler
                        and handler.stream is sys.stderr
                    ):
                        stack.callback(handler.setStream, handler.stream)
                        handler.setStream(self.messages)
            with self:
                self._running = True
                try:
                    yield
                finally:
                    self._running = False


@contextmanager
def recording_progress(
    description: str, total: int, enabled: bool = True
) -> Iterator[Optional[Callable[[], None]]]:
    """Return a thread-safe advance callback only for interactive stderr."""
    if not enabled or not sys.stderr or not sys.stderr.isatty():
        yield None
        return

    console = Console(stderr=True)
    if not console.is_terminal or console.is_dumb_terminal:
        yield None
        return

    display = RecordingProgress(
        TextColumn("{task.description}"),
        BarColumn(),
        TextColumn("{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )
    task = display.add_task(f"{description} {total} recording(s)...", total=total)
    with display.displaying():
        yield lambda: display.advance(task)
