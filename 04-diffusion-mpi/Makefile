# PHYS 421 Assignment 4. On the cluster run `module load foss/2025b` first.
MPICXX ?= mpicxx
CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall -Wextra
BIN := bin

all: $(BIN)/diffusion $(BIN)/pingpong $(BIN)/diffusion_O0 $(BIN)/diffusion_nofma $(BIN)/diffusion_generic

$(BIN):
	mkdir -p $(BIN)

$(BIN)/diffusion: diffusion.cpp | $(BIN)
	$(MPICXX) $(CXXFLAGS) $< -o $@

$(BIN)/pingpong: pingpong.cpp | $(BIN)
	$(MPICXX) $(CXXFLAGS) $< -o $@

# Variants for the compiler-flag comparison of question 3: unoptimized,
# optimized without FMA contraction, and optimized without -march=native.
$(BIN)/diffusion_O0: diffusion.cpp | $(BIN)
	$(MPICXX) -O0 -std=c++17 -Wall -Wextra $< -o $@

$(BIN)/diffusion_nofma: diffusion.cpp | $(BIN)
	$(MPICXX) -O3 -march=native -ffp-contract=off -std=c++17 -Wall -Wextra $< -o $@

$(BIN)/diffusion_generic: diffusion.cpp | $(BIN)
	$(MPICXX) -O3 -std=c++17 -Wall -Wextra $< -o $@

clean:
	rm -rf $(BIN)

.PHONY: all clean
