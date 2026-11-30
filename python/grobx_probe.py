"""grobx_probe -- what grobx's layout modules share: the offsets inside an object, and a C library's functions.

grobx's extension module holds this file and runs it as the module `grobx_probe` before a layout module, which
imports it: `flint/layout.py`, which finds python-flint's FLINT structs, and `sage/layout.py`, which finds Sage's
pointers to Singular's polynomials.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    # The C types of the arguments and results the layout modules call with.
    CType = type[ctypes.c_int64 | ctypes.c_uint64 | ctypes.c_int | ctypes.c_void_p]

__all__ = ["HEADER", "WORD", "Library", "offset", "word"]

WORD = ctypes.sizeof(ctypes.c_void_p)
# An object's own fields start after its Python header.
HEADER = object.__basicsize__


@dataclass(frozen=True)
class Library:
    """A C library a layout module calls, and the words its errors name it by."""

    handle: ctypes.CDLL
    name: str

    def address(self, symbol: str) -> int:
        """The address of the function `symbol`."""
        try:
            f = ctypes.CFUNCTYPE(None)((symbol, self.handle))
        except AttributeError:
            raise RuntimeError(f"grobx: {self.name} has no function {symbol}") from None
        at = ctypes.cast(f, ctypes.c_void_p).value
        if at is None:
            raise RuntimeError(f"grobx: {self.name} holds {symbol} at NULL")
        return at

    def function(self, symbol: str, restype: CType | None, *argtypes: CType) -> Callable[..., object]:
        """The function `symbol` with its C signature."""
        return ctypes.CFUNCTYPE(restype, *argtypes)(self.address(symbol))

    def table(self, functions: dict[str, str]) -> dict[str, int]:
        """A bridge's table of `functions`, each field the address of the function it names."""
        return {field: self.address(symbol) for field, symbol in functions.items()}


def offset(obj: object, test: Callable[[int], bool], owner: str) -> int:
    """The one offset inside `obj`, past its Python header, whose address passes `test`. `owner`, such as a
    package and its version, names in an error what made `obj`'s type."""
    size = type(obj).__basicsize__
    found = [at for at in range(HEADER, size - WORD + 1, WORD) if test(id(obj) + at)]
    if len(found) != 1:
        raise RuntimeError(
            f"grobx: {len(found)} offsets in {owner}'s {type(obj).__name__} of {size} bytes pass the probe, "
            f"not one: {found}"
        )
    return found[0]


def word(at: int) -> int | None:
    """The pointer-sized word at the address `at`."""
    return ctypes.c_void_p.from_address(at).value
