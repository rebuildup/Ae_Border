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
# Float-semantics note (SUPERVISION cross-product ruling): the reference
# contract is NO FMA contraction, pinned with -ffp-contract=off (GCC's default
# differs per platform; the old kernel's own FP output can change with
# contraction). Cross-platform bit-equality of the OLD implementation is
# explicitly NOT guaranteed — golden equality is defined under this exact
# build configuration. Do not add -march=native here.

CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Wno-unused-variable \
            -Wno-unused-but-set-variable -Wno-unused-function
ROOT := ..
# SDK-name forwarding headers for the renamed ref/stub headers (generated,
# untracked; see ref/make_sdk_name_shims.sh).
SDK_NAMES := $(ROOT)/.tmp/sdk_names
GOLDEN_DIR ?= $(ROOT)/verify/golden
# Commit the old kernel was extracted from (branch 1 head at Issue #4 start).
BASELINE_SHA ?= bc13272c7bc5f01901e21f70a5b6621cb35cfbaa
LEGACY_SHA256 := $(shell sha256sum Border_legacy.cpp | cut -d' ' -f1)

all: ref_harness libborder_ref.a

sdk_names:
	$(SHELL) make_sdk_name_shims.sh

ref_harness: harness.cpp Border_legacy.cpp $(wildcard stub/*.h) ac_abi.h Makefile sdk_names
	$(CXX) $(CXXFLAGS) -I stub -I $(SDK_NAMES) -I $(ROOT) -I . \
		-DBORDER_REF_BASELINE_SHA='"$(BASELINE_SHA)"' \
		-DBORDER_REF_SOURCE_SHA256='"$(LEGACY_SHA256)"' \
		-o $@ harness.cpp

libborder_ref.a: harness.o ffi.o
	ar rcs $@ harness.o ffi.o

harness.o: harness.cpp Border_legacy.cpp $(wildcard stub/*.h) ac_abi.h Makefile sdk_names
	$(CXX) $(CXXFLAGS) -I stub -I $(SDK_NAMES) -I $(ROOT) -I . \
		-DBORDER_REF_BASELINE_SHA='"$(BASELINE_SHA)"' \
		-DBORDER_REF_SOURCE_SHA256='"$(LEGACY_SHA256)"' \
		-c -o $@ harness.cpp

ffi.o: ffi.cpp ac_abi.h harness.cpp Makefile sdk_names
	$(CXX) $(CXXFLAGS) -I stub -I $(SDK_NAMES) -I $(ROOT) -I . -c -o $@ ffi.cpp

golden: ref_harness
	./ref_harness golden $(GOLDEN_DIR)

contract: ref_harness
	./ref_harness contract $(GOLDEN_DIR)

clean:
	rm -f ref_harness libborder_ref.a harness.o ffi.o

.PHONY: all golden contract clean sdk_names
