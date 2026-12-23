"""Wine classification shared interfaces. Run commands from the project root."""
import os
from pathlib import Path

# Keep plotting caches inside the writable project, including indirect imports.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".mplconfig"))
