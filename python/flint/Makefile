# make test -- builds grobx's wheel from this tree and runs test_flint.py against it and python-flint, in an
# environment of their own. PYTHON_FLINT names the python-flint: make test PYTHON_FLINT=python-flint==0.7.0.
# 0.7.0 is the first release with nmod_mpoly and fmpq_mpoly.

TARGET = ../../target
GROBX_WHEEL = grobx-flint-wheel
PYTHON_FLINT = python-flint>=0.9

.PHONY: grobx-wheel test

grobx-wheel:
	rm -rf $(TARGET)/$(GROBX_WHEEL)
	uvx --from 'maturin>=1.9,<2' maturin build --release -i 3.12 --manifest-path ../Cargo.toml \
	  --out $(TARGET)/$(GROBX_WHEEL)

# --no-project leaves this directory's environment out: the test is of this tree's wheel alone.
test: grobx-wheel
	uv run --no-project --python 3.12 --with $(TARGET)/$(GROBX_WHEEL)/*.whl --with '$(PYTHON_FLINT)' \
	  --with pytest python -m pytest -q -p no:cacheprovider test_flint.py
