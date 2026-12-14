import hashlib
import json
import struct
import unittest

from benchmarks.run import HERE, ROOT, digest, prompts, summarize


def read(path):
    return json.loads(path.read_bytes())


class BenchmarkTests(unittest.TestCase):
    def test_model_layout(self):
        model = ROOT / "models/booltree30.q8"
        data = model.read_bytes()
        meta = read(model.with_suffix(".q8.json"))
        self.assertEqual(hashlib.sha256(data).hexdigest(), meta["sha256"])
        self.assertEqual(len(data), meta["file_bytes"])
        self.assertLessEqual(len(data), 0x6F0000)
        offset, count, trie = struct.unpack_from("<3I", data, 52)
        self.assertEqual(count, 1)
        m, = meta["models"]
        d, ff, layers, size = struct.unpack_from("<4I", data, offset)
        self.assertEqual((d, ff, layers), (64, 128, 5))
        self.assertEqual((d, ff, layers), (m["d"], m["ff"], m["layers"]))
        self.assertEqual(struct.unpack_from("<I", data, 8)[0], 8)
        routes = data[offset - 4096:offset]
        head = data[offset - 5104:offset - 4096]
        self.assertEqual(hashlib.sha256(routes).hexdigest(), m["routes_sha256"])
        self.assertEqual(hashlib.sha256(head).hexdigest(), m["calibration_sha256"])
        for entry, in struct.iter_unpack("<H", routes):
            self.assertLess((entry & 2047) + (entry >> 11), 2048)
        body = data[offset + 16:trie]
        self.assertEqual(len(body), m["weight_bytes"])
        self.assertEqual(len(body) - size, m["rows"] * 14)
        self.assertEqual(hashlib.sha256(body).hexdigest(), m["weight_sha256"])
        self.assertEqual(hashlib.sha256(body[:size]).hexdigest(), m["dense_sha256"])
        self.assertEqual(hashlib.sha256(body[size:]).hexdigest(), m["table_sha256"])
        self.assertTrue(all(body[size + 13::14]))
        dense = d * (2048 * 2 + 64 + 1 + layers * (2 + 4 * d) + 2 * (4 * ff + 48))
        self.assertEqual(dense + m["rows"] * d, m["parameters"])
        self.assertGreaterEqual(m["parameters"], 30_000_000)
        self.assertLess(len(data) + 2 * 72 * (64 + 64 + 128 + 256 + 256), 8 * 1024 * 1024)
        self.assertEqual(read(HERE / "quality.json")["booltree30"]["weight_sha256"], m["weight_sha256"])

    def test_board_runs(self):
        meta = read(ROOT / "models/booltree30.q8.json")
        series_list = read(HERE / "hardware.json")
        guarded = series_list[1]
        self.assertEqual(len(series_list), 4)
        for i, series in enumerate(series_list):
            guard, count = i % 2, 128 if i < 2 else 256
            self.assertEqual(series["tokens_per_prompt"], count)
            self.assertEqual(guard, series["sampling"].get("guard", 0))
            self.assertEqual(series["board"]["model_sha256"], meta["sha256"])
            self.assertEqual(series["board"]["story_count"], 1)
            self.assertEqual(series["sampling"]["index"], 0)
            self.assertEqual(summarize(series)["tokens"], len(prompts(guard)) * count)
        sample = read(HERE / "example.json")
        self.assertEqual(guarded["board"], sample["board"])
        self.assertEqual(guarded["sampling"], sample["sampling"])
        r = sample["run"]
        i = prompts(True).index(r["prompt"])
        self.assertEqual(r["seed"], guarded["runs"][i]["seed"])
        self.assertEqual(guarded["runs"][i]["ids_sha256"], digest(r["ids"]))
