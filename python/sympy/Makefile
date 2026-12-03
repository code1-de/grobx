# make test -- builds grobx's wheel from this tree and runs test_sympy.py against it and SymPy, in an environment
# of their own. SYMPY names the SymPy: make test SYMPY=sympy==1.13.0.

TARGET = ../../target
GROBX_WHEEL = grobx-sympy-wheel
SYMPY = sympy>=1.13

.PHONY: grobx-wheel test

grobx-wheel:
	rm -rf $(TARGET)/$(GROBX_WHEEL)
	uvx --from 'maturin>=1.9,<2' maturin build --release -i 3.12 --manifest-path ../Cargo.toml \
	  --out $(TARGET)/$(GROBX_WHEEL)

# --no-project leaves this directory's environment out: the test is of this tree's wheel alone.
test: grobx-wheel
	uv run --no-project --python 3.12 --with $(TARGET)/$(GROBX_WHEEL)/*.whl --with '$(SYMPY)' \
	  --with pytest python -m pytest -q -p no:cacheprovider test_sympy.py
