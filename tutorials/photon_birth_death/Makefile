CXX      := g++
#CXXFLAGS := -std=c++17 -O3 -fopenmp
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic
LIQUID_ROOT := ../..
INCLUDES    := -I$(LIQUID_ROOT)/include
SOURCES     := $(LIQUID_ROOT)/src/core/rng.cpp

TARGETS := photon_birth_death 
all: $(TARGETS)

%: %.cpp
	$(CXX) $< $(SOURCES) $(CXXFLAGS) $(INCLUDES) -o $@

clean:
	rm -f $(TARGETS) *csv *png

.PHONY: all clean
      
