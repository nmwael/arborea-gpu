import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Keep test outputs out of the real outputs/ folder. Must be set before
# server.config is imported, because settings are read at import time.
os.environ.setdefault("VGI_OUTPUT_DIR", tempfile.mkdtemp(prefix="vgi-test-out-"))
