import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from firmware.device import Device

EXAMPLE = json.loads((Path(__file__).resolve().parents[1] / "benchmarks/example.json").read_bytes())


def wire(*lines):
    dev = Device.__new__(Device)
    dev.serial = Mock()
    dev.timeout = 1
    dev.buffer = bytearray(("\r\n".join(lines) + "\r\n").encode())
    return dev


class SerialTests(unittest.TestCase):
    def test_recorded_transaction(self):
        r = EXAMPLE["run"]
        dev = wire(
            "Booting",
            "BT ready",
            "BT info protocol=1 target=esp32s3",
            "BT memory sram_free=102400",
            "BT config fast=1 cache_bytes=166592",
            "BT sampling index=0 temperature=62 min_p=0 top_p=100 guard=1",
            "BT text " + r["text"].encode().hex(),
            "BT timing "
            + " ".join(f"{k}={r[k]}" for k in ("decode_us", "prefill_us", "ttft_us", "tokenize_us")),
            "BT input " + " ".join(map(str, r["input_ids"])),
            *(f"BT token {i} {t}" for i, t in zip(r["ids"], r["latency_us"], strict=True)),
            "BT memory sram_free=102400",
            "BT done",
        )
        self.assertEqual(dev.info()[0]["target"], "esp32s3")
        dev.configure()
        self.assertEqual(dev.sampling(0, 62, 0, 100, True), EXAMPLE["sampling"])
        row = dev.generate(r["prompt"], r["seed"], 128)
        for key in ("text", "ids", "latency_us", "eos_count", "input_ids", "decode_us"):
            self.assertEqual(row[key], r[key])
        dev.serial.write.assert_called_with(f"run 27433 128 2 {r['prompt']}\n".encode())

    def test_eos_and_fixed_length(self):
        def reply(*ids, elapsed=50):
            return wire(
                "BT text 3c7c656e646f66746578747c3e",
                f"BT timing decode_us={elapsed} prefill_us=9 tokenize_us=1 ttft_us=18",
                "BT input 0 1",
                *(f"BT token {i} 50" for i in ids),
                "BT done",
            )

        self.assertEqual(reply(0).generate("A", 0, 10)["ids"], [0])
        batch = reply(0, 0, elapsed=100)
        self.assertEqual(batch.generate("A", 0, 2, False)["eos_count"], 2)
        batch.serial.write.assert_called_with(b"run 0 2 0 A\n")
        for bad in (reply(0, 1, elapsed=100), reply(1), reply(1, 2), reply(2048)):
            with self.assertRaises(RuntimeError):
                bad.generate("A", 1, 2)

    def test_rejects_wrong_settings_and_multiline_commands(self):
        dev = wire("BT sampling index=0 temperature=62 min_p=0 top_p=100")
        with self.assertRaises(RuntimeError):
            dev.sampling(0, 62, 0, 100, True)
        with self.assertRaises(ValueError):
            dev.generate("A\ninfo", 42, 1)
