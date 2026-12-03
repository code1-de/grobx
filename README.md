# grobx

grobx computes reduced Gröbner bases of polynomial ideals over prime fields
GF(p), p a prime below 2^64, and over the rationals ℚ. GF(2) takes a path of
its own, with rows packed into machine words, and is much faster than the
other primes. grobx is a Rust crate
with a command-line program, a Python extension module, and a C interface.
All four take the ideal's generators as text and return the basis as text. The Rust crate, the
Python module, and the C interface also take FLINT's `nmod_mpoly` and `fmpq_mpoly` and return the
basis as them. grobx computes on all the machine's threads by default, or on as many as a call
names; in the browser on one.

Over ℚ, GF(p), and GF(2), grobx is at least 10× faster than any other software.
[grobx.com/benchmarks.html](https://grobx.com/benchmarks.html) gives the time and memory of every
instance.

grobx runs on Linux on x86-64 and aarch64, on Windows on x86-64, and on macOS on Apple Silicon
and Intel.
It also builds for the browser, `wasm32-unknown-unknown`, as the module in `wasm/`, which
[grobx.com/live.html](https://grobx.com/live.html) runs.

## Python

```sh
pip install grobx
```

The wheels are for Python 3.12 and later, the free-threaded 3.14t and 3.15t included, on Linux on
x86-64 and aarch64, with glibc or musl, on Windows on x86-64 and ARM64, and on macOS on Apple
Silicon and Intel.

```python
import grobx

r = grobx.groebner("x,y\n7\nx^2+y,\nx*y-1\n")
r.basis    # '[y^2+x,\nx*y+6,\nx^2+y]:\n'
```

python-flint's polynomials go in and come back as python-flint's:

```python
import flint

ctx = flint.nmod_mpoly_ctx.get(names=("x", "y"), ordering="degrevlex", modulus=7)
x, y = ctx.gens()
grobx.groebner([x**2 + y, x*y - 1]).basis
# [y^2 + x, x*y + 6, x^2 + y]
```

[python/README.md](python/README.md), _python-flint_, describes the call.

SymPy's `Expr`s and `Poly`s go in, and the basis comes back as `Poly`s:

```python
from sympy import symbols

x, y = symbols("x y")
grobx.groebner([x**2 + y, x*y - 1], gens=(x, y), modulus=7).basis
# [Poly(x + y**2, x, y, modulus=7), Poly(x*y - 1, x, y, modulus=7), Poly(x**2 + y, x, y, modulus=7)]
```

[python/README.md](python/README.md), _SymPy_, describes the call.

## Rust

```sh
cargo add grobx
```

```rust
let outcome = grobx::groebner("x,y\n7\nx^2+y,\nx*y-1\n", &grobx::Params::default())?;
assert_eq!(outcome.basis, "[y^2+x,\nx*y+6,\nx^2+y]:\n");
```

The input is msolve's format: the variables on line 1, the characteristic
on line 2, a prime below 2^64 for GF(p) or 0 for ℚ, then the generators,
separated by commas.

## Sage

```sh
sage -pip install grobx-sage
```

```sage
import grobx_sage
R.<x,y> = PolynomialRing(GF(7))
grobx_sage.groebner_basis(R.ideal(x^2 + y, x*y - 1))
# [x^2 + y, x*y - 1, y^2 + x]
```

[sage/README.md](sage/README.md) describes the orders and keywords it takes.

## Command line, C, and Maple

Each [release](https://github.com/code1-de/grobx/releases) carries the command-line program for
Linux on x86-64 and aarch64, Windows on x86-64, and macOS on Apple Silicon and Intel, each as a zip
with the manual and the Maple package. macOS keeps a program downloaded by a browser from running,
as no Apple signature vouches for it; once unzipped, it runs after:

```sh
xattr -d com.apple.quarantine grobx
```

All three also build from a clone of the repository:

```sh
git clone https://github.com/code1-de/grobx
cd grobx
```

The command-line program:

```sh
cargo build --release -p grobx-cli
target/release/grobx instance.ms > basis.txt
```

The C library: `cargo build --release -p grobx-c` writes
`target/release/libgrobxc.so`, `libgrobxc.dylib` on macOS, or `grobxc.dll`
on Windows. A C program includes `c/grobx.h` and links with `-lgrobxc`, on
Windows against the import library `grobxc.dll.lib`. `c/grobx_flint.h`, compiled against the
caller's FLINT, computes the bases of FLINT's `nmod_mpoly` and `fmpq_mpoly`.

The Maple package `maple/Grobx.mpl`, which runs the command-line program
from the `PATH` or from the path in `GROBX`:

```maple
read "maple/Grobx.mpl":
with(Grobx):
Basis([x^2 + y, x*y - 1], tdeg(x, y), characteristic = 7);
# [y^2 + x, x*y + 6, x^2 + y]
```

[maple/README.md](maple/README.md) describes it.

## Documentation

[MANUAL.md](MANUAL.md) describes every interface, the input and output
formats, how a call behaves, and the design of the engine.
[grobx.com](https://grobx.com) has the benchmarks and the instance corpus.

## License

GPL-3.0-only, see [LICENSE](LICENSE). Copyright Code1 GmbH.

Code1 GmbH also offers grobx under a commercial license.
