"""docs/openapi.json must match the live models: run scripts/export_openapi.py after changing one."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def test_committed_openapi_is_current():
    import export_openapi

    committed = (ROOT / "docs" / "openapi.json").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert committed == export_openapi.spec(), "stale docs/openapi.json: python scripts/export_openapi.py"


def test_every_graphics_endpoint_is_in_the_spec():
    import json

    import export_openapi

    paths = json.loads(export_openapi.spec())["paths"]
    for p in ("/v1/portraits/generate", "/v1/textures/generate", "/v1/sprites/generate", "/v1/items/generate",
              "/v1/effects/generate", "/v1/audio/generate"):
        assert p in paths
