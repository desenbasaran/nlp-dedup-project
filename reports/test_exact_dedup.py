import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from exact_dedup import build


class CharacterTokenizer:
    def encode_batch(self, texts, *, add_special_tokens):
        assert add_special_tokens is False
        return [SimpleNamespace(ids=list(text)) for text in texts]


class ExactDedupTest(unittest.TestCase):
    def test_only_identical_text_is_removed(self):
        rows = [
            {"text": "alpha", "doc_id": "same", "meta": {"digest": "same"}},
            {"text": "alpha", "doc_id": "different", "meta": {"digest": "different"}},
            {"text": "alphb", "doc_id": "same", "meta": {"digest": "same"}},
            {"text": "alpha ", "doc_id": "same", "quality_signals": {"score": 1}},
        ]
        lines = [json.dumps(row).encode("utf-8") + b"\n" for row in rows]
        lines[-1] = lines[-1].rstrip(b"\n")

        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            source = output / "source.jsonl"
            source.write_bytes(b"".join(lines))
            manifest = build(source, output, CharacterTokenizer(), {})

            self.assertEqual((output / "exact_deduplicated.jsonl").read_bytes(),
                             lines[0] + lines[2] + lines[3])
            self.assertEqual((output / "exact_removed_documents.jsonl").read_bytes(), lines[1])
            self.assertEqual(source.read_bytes(), b"".join(lines))
            self.assertEqual(json.loads((output / "manifest.json").read_text()), manifest)
            self.assertEqual(manifest["document_counts"], {
                "original": 4, "kept": 3, "removed": 1, "percent_removed": 25.0,
            })
            self.assertEqual(manifest["token_counts"], {
                "original": 21, "remaining": 16, "removed": 5,
                "percent_removed": 100 * 5 / 21,
            })


if __name__ == "__main__":
    unittest.main()
