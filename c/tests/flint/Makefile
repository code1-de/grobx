# make -- builds the tree's libgrobxc and test_flint against the system's FLINT, and runs it.
# make sanitized -- the same, test_flint built with AddressSanitizer and UndefinedBehaviorSanitizer.
#
# The test needs FLINT's headers and library, which `cargo test` does not: it stands outside the workspace's test
# code, and the container of the loop installs no FLINT.

WORKSPACE = ../../..
LIB = $(WORKSPACE)/target/checked
CC = gcc
WARNINGS = -Wall -Wextra -Wconversion -Wsign-conversion -Wshadow -Wmissing-prototypes -Wstrict-prototypes \
           -Wjump-misses-init -pedantic -Werror
CFLAGS = -std=c17 $(WARNINGS) -I../..
LDLIBS = -L$(LIB) -Wl,-rpath,$(abspath $(LIB)) -lgrobxc -lflint -lgmp
SANITIZE = -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer

.PHONY: run sanitized lib

run: test_flint
	./test_flint

sanitized: test_flint_sanitized
	./test_flint_sanitized

lib:
	cargo build --profile checked -p grobx-c --manifest-path $(WORKSPACE)/Cargo.toml

test_flint: test_flint.c ../../grobx_flint.h ../../grobx.h lib
	$(CC) $(CFLAGS) -O2 -o $@ test_flint.c $(LDLIBS)

test_flint_sanitized: test_flint.c ../../grobx_flint.h ../../grobx.h lib
	$(CC) $(CFLAGS) $(SANITIZE) -o $@ test_flint.c $(LDLIBS)
