#!/usr/bin/env bash

# Exit immediately if a command exits with a non-zero status
set -e

# Function to clean generated files
clean() {
    echo "Cleaning generated files..."
    rm -f jaynes_cummings *.csv *.png *.pdf
    make clean 2>/dev/null || true
    echo "Clean complete."
}

# Check for 'clean' flag or argument
if [[ "$1" == "clean" || "$1" == "--clean" ]]; then
    clean
    exit 0
fi

echo "Compiling..."
make

echo "Running Jaynes-Cummings simulation..."
./jaynes_cummings

echo "Generating QuTiP reference data..."
python3 generate_qutip_jaynes_cummings.py

echo "Plotting results..."
python3 plot_jaynes_cummings.py

echo "Done!"
