"""The part of `grobx.groebner` on SymPy's polynomials that takes SymPy: its ring, its terms, and its `Poly`s.

The extension module grobx holds this source and runs it at the first call whose input is SymPy's, so that SymPy is
loaded by then and grobx imports it nowhere else. `src/sympy.rs` calls `ring` once, `terms` once per generator, and
`polys` on the basis.
"""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING, SupportsIndex

from sympy import QQ, Basic, Expr, Poly
from sympy.polys.polyerrors import BasePolynomialError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from fractions import Fraction

    from sympy.polys.domains.domain import Domain

    Monomial = tuple[int, ...]

# SymPy's order names that grobx names otherwise; `lex` and `grevlex` mean the same in both. The core's parser takes
# one name per order, since a name read without its program can mean another order, and here the program is known.
ORDERS = {"grlex": "deglex"}


class RefusedError(ValueError):
    """What grobx cannot take, which the call raises as grobx.Invalid."""


@dataclass(frozen=True)
class Ring:
    gens: tuple[Basic, ...]
    # The prime, or 0 for Q.
    characteristic: int
    # grobx's name of the order.
    order: str
    # Whether the generators are Exprs, not Polys.
    expressions: bool


def field_of(domain: Domain) -> int | None:
    """The characteristic of the field a Poly over `domain` is read in, 0 for Q; None for a domain of neither."""
    if domain.is_ZZ or domain.is_QQ:
        return 0
    if domain.is_FiniteField:
        return int(domain.characteristic())
    return None


def prime(modulus: object) -> int:
    """`modulus` as an int of at least 2; the engine tells whether it is a prime."""
    if isinstance(modulus, bool) or not isinstance(modulus, SupportsIndex):
        raise TypeError("modulus: a prime, an int")
    p = index(modulus)
    # 0 names Q to the engine, which a modulus never does.
    if p < 2:  # noqa: PLR2004
        raise RefusedError(f"modulus {p}: a prime below 2^64")
    return p


def variables(gens: object) -> tuple[Basic, ...]:
    # Poly takes no string for a generator, and raises an AttributeError on one.
    if not isinstance(gens, (list, tuple)) or not all(isinstance(g, Basic) for g in gens):
        raise TypeError("gens: a list or a tuple of the variables, SymPy's symbols")
    try:
        return Poly(0, *gens).gens
    except BasePolynomialError as e:
        raise RefusedError(f"gens: {e}") from e


def ring(first: object, gens: object, modulus: object, order: str | None) -> Ring:
    """The ring of a call whose first generator is `first` under the keywords `gens`, `modulus`, and `order`."""
    named = "grevlex" if order is None else ORDERS.get(order, order)
    if isinstance(first, Poly):
        p = field_of(first.domain)
        if gens is not None and variables(gens) != first.gens:
            raise RefusedError(f"gens {gens}: the Polys' gens are {first.gens}")
        # A first Poly of another domain is refused by `terms`, which names it.
        if modulus is not None and p is not None and prime(modulus) != p:
            raise RefusedError(f"modulus {modulus}: the Polys are over {first.domain}")
        return Ring(first.gens, p or 0, named, expressions=False)
    if gens is None:
        raise RefusedError("gens: Exprs need the variables, the largest first")
    p = 0 if modulus is None else prime(modulus)
    return Ring(variables(gens), p, named, expressions=True)


def terms(ring: Ring, poly: object) -> list[tuple[Monomial, int, int]]:
    """The terms of the generator `poly`: of each its exponents and its coefficient's numerator and denominator."""
    if isinstance(poly, Poly) and not ring.expressions:
        p = field_of(poly.domain)
        if p is None:
            raise RefusedError(f"grobx computes over QQ and GF(p), not over {poly.domain}")
        if (poly.gens, p) != (ring.gens, ring.characteristic):
            raise TypeError("groebner takes Polys of one set of gens and one field, which differ")
        exact = poly
    elif isinstance(poly, Expr) and ring.expressions:
        try:
            exact = Poly(poly, *ring.gens)
        except BasePolynomialError as e:
            raise RefusedError(f"no polynomial in gens: {e}") from e
        # A symbol missing from gens, a float, or a root leaves the coefficients outside Q.
        if field_of(exact.domain) != 0:
            raise RefusedError(f"coefficients outside QQ, in {exact.domain}: gens names every variable")
    else:
        raise TypeError("groebner takes SymPy's Polys or its Exprs, one kind in a call")
    return [(monomial, int(c.p), int(c.q)) for monomial, c in exact.as_dict().items()]


def polys(
    ring: Ring,
    basis: Sequence[Mapping[Monomial, int]],
    cofactors: Sequence[Sequence[Mapping[Monomial, int | Fraction]]] | None,
) -> tuple[list[Poly], list[list[Poly]] | None]:
    """The basis and cofactors of terms as `Poly`s of `ring`, the basis monic and each cofactor row scaled with it."""

    def poly(element: Mapping[Monomial, int | Fraction], lead: int) -> Poly:
        if ring.characteristic:
            return Poly.from_dict(dict(element), *ring.gens, modulus=ring.characteristic)
        over_lead = {m: QQ(c.numerator, c.denominator * lead) for m, c in element.items()}
        return Poly.from_dict(over_lead, *ring.gens, domain=QQ)

    # An element's terms come in decreasing order, so its first is the leading one; over GF(p) that is 1.
    leads = [next(iter(element.values())) for element in basis]
    monic = [poly(element, lead) for element, lead in zip(basis, leads, strict=True)]
    if cofactors is None:
        return monic, None
    return monic, [[poly(c, lead) for c in row] for row, lead in zip(cofactors, leads, strict=True)]
