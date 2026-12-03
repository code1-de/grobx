# The types of grobx's Python module, built from .., for the type checks of ../flint and ../sympy alone: a stub
# shipped in grobx's wheel would make the wheel a package around the module.

from collections.abc import Iterable
from fractions import Fraction
from os import PathLike
from typing import overload

from flint import fmpq_mpoly, nmod_mpoly
from sympy import Basic, Expr, Poly

__version__: str

class Error(Exception): ...

# grobx's names, which a caller reads as grobx.Invalid, grobx.Stopped, and grobx.Rejected: the module
# name says Error, so the classes carry no Error suffix.
class Invalid(Error, ValueError): ...  # noqa: N818

class Stopped(Error):  # noqa: N818
    stopped: str
    seed: int
    report: str | None
    sink_error: str | None

class Rejected(Error):  # noqa: N818
    flaw: str
    seed: int
    report: str | None
    sink_error: str | None

class Cancel:
    def __init__(self) -> None: ...
    def set(self) -> None: ...
    def is_set(self) -> bool: ...

class Result[B, C]:
    @property
    def basis(self) -> B: ...
    @property
    def cofactors(self) -> C | None: ...
    @property
    def report(self) -> str | None: ...
    @property
    def sink_error(self) -> str | None: ...
    @property
    def seed(self) -> int: ...

class SageResult:
    @property
    def basis(self) -> list[dict[tuple[int, ...], int]] | None: ...
    @property
    def stopped(self) -> str | None: ...
    @property
    def cofactors(self) -> list[list[dict[tuple[int, ...], int | Fraction]]] | None: ...
    @property
    def certified(self) -> bool | None: ...
    @property
    def flaw(self) -> str | None: ...
    @property
    def report(self) -> str | None: ...
    @property
    def sink_error(self) -> str | None: ...
    @property
    def seed(self) -> int: ...

@overload
def groebner(
    input: str,
    *,
    order: str | None = None,
    threads: int = 0,
    seed: int | None = None,
    deadline: int | None = None,
    cancel: Cancel | None = None,
    memory: int | None = None,
    checker: float | None = None,
    cofactors: bool = False,
    exact_reduction: bool = False,
    report: bool = False,
    report_file: str | PathLike[str] | None = None,
) -> Result[str, str]: ...
@overload
def groebner[P: (nmod_mpoly, fmpq_mpoly)](
    input: Iterable[P],
    *,
    order: str | None = None,
    threads: int = 0,
    seed: int | None = None,
    deadline: int | None = None,
    cancel: Cancel | None = None,
    memory: int | None = None,
    checker: float | None = None,
    cofactors: bool = False,
    exact_reduction: bool = False,
    report: bool = False,
    report_file: str | PathLike[str] | None = None,
) -> Result[list[P], list[list[P]]]: ...
@overload
def groebner(
    input: Iterable[Expr | Poly],
    *,
    order: str | None = None,
    gens: list[Basic] | tuple[Basic, ...] | None = None,
    modulus: int | None = None,
    threads: int = 0,
    seed: int | None = None,
    deadline: int | None = None,
    cancel: Cancel | None = None,
    memory: int | None = None,
    checker: float | None = None,
    cofactors: bool = False,
    exact_reduction: bool = False,
    report: bool = False,
    report_file: str | PathLike[str] | None = None,
) -> Result[list[Poly], list[list[Poly]]]: ...

# Sage's MPolynomial_libsingular and MPolynomial_polydict, which this directory's environment does not install.
def groebner_sage(
    polys: Iterable[object],
    *,
    order: str = "grevlex",
    threads: int = 0,
    seed: int | None = None,
    deadline: int | None = None,
    cancel: Cancel | None = None,
    memory: int | None = None,
    checker: float | None = None,
    cofactors: bool = False,
    exact_reduction: bool = False,
    report: bool = False,
    report_file: str | PathLike[str] | None = None,
) -> SageResult: ...
