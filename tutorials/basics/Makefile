CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic
LIQUID_ROOT := ../..
INCLUDES    := -I$(LIQUID_ROOT)/include
SOURCES     := $(LIQUID_ROOT)/src/core/rng.cpp
EXAMPLES = 01_decay 02_observables 03_driven_qubit 04_adaptive_stopping 05_sparse_oscillator 06_four_qubit_chain 07_five_qubit_ghz 08_six_qubit_ising 09_eight_qubit_chain

all: $(EXAMPLES)
%: %.cpp
	$(CXX) $< $(SOURCES) $(CXXFLAGS) $(INCLUDES) -o $@

clean:
	rm -f $(TARGETS) *csv *png

.PHONY: all clean
      
