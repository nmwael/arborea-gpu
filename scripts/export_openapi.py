"""Write the server's OpenAPI spec to docs/openapi.json (no GPU, no model loading).

Run after changing a request or response model; tests/test_openapi.py fails while the file is stale.
Consumers (Arborea) copy this file so agents can read exact fields while the server is down.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def spec() -> str:
    from server.api import app

    return json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    out = ROOT / "docs" / "openapi.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(spec(), encoding="utf-8", newline="\n")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
