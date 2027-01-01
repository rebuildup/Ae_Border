# Reference harness Makefile for the verbatim old Border kernel.
#
#   make -C ref            build ref_harness + libborder_ref.a (-O2)
#   make -C ref golden     regenerate verify/golden/ (raw dumps + manifest.json)
#   make -C ref contract   regenerate verify/golden/contract-ref.json
#   make -C ref clean
#
# Golden values must be generated with the kernel default (single-threaded);
# do not set BORDER_THREADS when running `make golden`.
#
# Float-semantics note: -O2 without -ffast-math / -ffp-contract keeps every
# FP expression on the SSE2 baseline (no FMA contraction), which is what the
# golden equality with the Rust core relies on. Do not add -march=native here.

CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wno-unused-variable \
            -Wno-unused-but-set-variable -Wno-unused-function
ROOT := ..
GOLDEN_DIR ?= $(ROOT)/verify/golden
# Commit the old kernel was extracted from (branch 1 head at Issue #4 start).
BASELINE_SHA ?= bc13272c7bc5f01901e21f70a5b6621cb35cfbaa
LEGACY_SHA256 := $(shell sha256sum Border_legacy.cpp | cut -d' ' -f1)

all: ref_harness libborder_ref.a

ref_harness: harness.cpp Border_legacy.cpp $(wildcard ae_stub/*.h) ac_abi.h Makefile
	$(CXX) $(CXXFLAGS) -I ae_stub -I $(ROOT) -I . \
		-DBORDER_REF_BASELINE_SHA='"$(BASELINE_SHA)"' \
		-DBORDER_REF_SOURCE_SHA256='"$(LEGACY_SHA256)"' \
		-o $@ harness.cpp

libborder_ref.a: harness.o ffi.o
	ar rcs $@ harness.o ffi.o

harness.o: harness.cpp Border_legacy.cpp $(wildcard ae_stub/*.h) ac_abi.h Makefile
	$(CXX) $(CXXFLAGS) -I ae_stub -I $(ROOT) -I . \
		-DBORDER_REF_BASELINE_SHA='"$(BASELINE_SHA)"' \
		-DBORDER_REF_SOURCE_SHA256='"$(LEGACY_SHA256)"' \
		-c -o $@ harness.cpp

ffi.o: ffi.cpp ac_abi.h harness.cpp Makefile
	$(CXX) $(CXXFLAGS) -I ae_stub -I $(ROOT) -I . -c -o $@ ffi.cpp

golden: ref_harness
	./ref_harness golden $(GOLDEN_DIR)

contract: ref_harness
	./ref_harness contract $(GOLDEN_DIR)

clean:
	rm -f ref_harness libborder_ref.a harness.o ffi.o

.PHONY: all golden contract clean
