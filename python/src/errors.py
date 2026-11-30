"""grobx's exceptions. The extension module grobx runs this source once, at its import, and holds its classes.

Every class names grobx as its module, which is where a caller reaches it.
"""

from __future__ import annotations


class Error(Exception):
    """Everything grobx raises on its own."""

    __module__ = "grobx"


class Invalid(Error, ValueError):
    """An instance or a parameter grobx cannot take."""

    __module__ = "grobx"


class Stopped(Error):
    """A bound stopped the call: `stopped` names it, "deadline", "cancel", or "memory".

    `seed` is the seed the call ran under, `report` the call report where the call asked for it, and
    `sink_error` the first error the report file's writes met.
    """

    __module__ = "grobx"

    def __init__(self, message: str, stopped: str, seed: int, report: str | None, sink_error: str | None) -> None:
        super().__init__(message)
        self.stopped = stopped
        self.seed = seed
        self.report = report
        self.sink_error = sink_error


class Rejected(Error):
    """The checker rejected the basis for the reason `flaw`, and no basis leaves the call.

    The other fields as `Stopped`'s. The seed and the instance give the rejected basis again, by the
    same call without the checker.
    """

    __module__ = "grobx"

    def __init__(self, message: str, flaw: str, seed: int, report: str | None, sink_error: str | None) -> None:
        super().__init__(message)
        self.flaw = flaw
        self.seed = seed
        self.report = report
        self.sink_error = sink_error
