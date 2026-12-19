"""Public pack publishing must withhold inventories that are not OPEN."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLISHER = ROOT / "scripts" / "publish_volunteer_packs.py"


def load_sources_guard():
    source = PUBLISHER.read_text(encoding="utf-8")
    start = source.index("BLOCKED_SOURCE_TIERS")
    end = source.index("def safe_read_json")
    namespace: dict[str, object] = {}
    exec(source[start:end], namespace)
    return namespace["sources_inventory_blocks_public"]


class TestPublishVolunteerPacks(unittest.TestCase):
    def test_restricted_and_sensitive_inventories_are_withheld(self) -> None:
        blocks_public = load_sources_guard()
        self.assertTrue(blocks_public({"opsec_tier": "RESTRICTED"}))
        self.assertTrue(blocks_public({"opsec_tier": "sensitive"}))

    def test_open_or_unmarked_inventories_stay_publishable(self) -> None:
        blocks_public = load_sources_guard()
        self.assertFalse(blocks_public({"opsec_tier": "OPEN"}))
        self.assertFalse(blocks_public({"sources": []}))
        self.assertFalse(blocks_public(None))


if __name__ == "__main__":
    unittest.main()
