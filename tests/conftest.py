import sys  # Provides access to system-specific parameters and functions
from pathlib import Path  # To handle file system paths in a cross-platform way

# Get the root directory of the project
# __file__ is the current file, resolve() gets the absolute path,
# parents[1] goes up two levels (from current file to project root)
ROOT_DIR = Path(__file__).resolve().parents[1]

# Add the root directory to the start of the Python module search path
# This allows importing modules from the project root no matter where the script is run
sys.path.insert(0, str(ROOT_DIR))