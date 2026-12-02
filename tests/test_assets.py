import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("asset_tools", ROOT / "tools/prepare_assets.py")
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)


class AssetTests(unittest.TestCase):
    def records(self, payload=b"test"):
        return {"data/PRMU/example.json": dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())}

    def test_copy_check_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source = Path(directory) / "out", Path(directory) / "in"
            records = self.records()
            original = source / next(iter(records))
            original.parent.mkdir(parents=True)
            original.write_bytes(b"test")
            assets.prepare(root, records, source)
            assets.prepare(root, records)
            assets.prepare(root, records, source)
            self.assertEqual((root / next(iter(records))).read_bytes(), b"test")
            self.assertNotEqual(original.stat().st_ino, (root / next(iter(records))).stat().st_ino)

    def test_invalid_inputs_do_not_copy_or_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source = Path(directory) / "out", Path(directory) / "in"
            records = self.records()
            with self.assertRaisesRegex(ValueError, "no files copied"):
                assets.prepare(root, records, source)
            self.assertFalse(root.exists())
            existing = root / next(iter(records))
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"keep")
            with self.assertRaisesRegex(ValueError, "not overwritten"):
                assets.prepare(root, records, source)
            self.assertEqual(existing.read_bytes(), b"keep")

    def test_reject_traversal_code_and_external_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "out"
            root.mkdir()
            for relative in ("../escape", "/tmp/escape", "run.py", "data/PRMU/../../../escape"):
                with self.assertRaises(ValueError):
                    assets.asset_path(root, relative)
            (root / "data").symlink_to(Path(directory), target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "escapes"):
                assets.asset_path(root, "data/PRMU/example.json")


if __name__ == "__main__":
    unittest.main()
