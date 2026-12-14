"""Summarize the archived runs, check host parity or benchmark the attached ESP32-S3."""

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def prompts(guard):
    return (HERE / ("guarded.txt" if guard else "prompts.txt")).read_text("ascii").splitlines()


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}H", *ids)).hexdigest()


def summarize(series):
    rows = series["runs"]
    count = series["tokens_per_prompt"]
    if count not in (128, 256):
        raise ValueError("Expected 128 or 256 tokens per opening.")
    guarded = bool(series["sampling"].get("guard"))
    if len(rows) != len(prompts(guarded)):
        raise ValueError("Wrong number of prompts.")
    for i, r in enumerate(rows):
        times = r["latency_us"]
        if (
            len(times) != count
            or min(times) <= 0
            or r["seed"] != (27433 if guarded else 42060 + i)
            or not 0 <= r["decode_us"] - sum(times) <= 1000
        ):
            raise ValueError(f"Inconsistent timing or seed at prompt {i}.")
    elapsed = sum(r["decode_us"] for r in rows)
    times = sorted(t for row in rows for t in row["latency_us"])
    return {
        "tokens": len(times),
        "tps": len(times) * 1e6 / elapsed,
        "p50": times[math.ceil(len(times) * 0.50) - 1] / 1000,
        "p95": times[math.ceil(len(times) * 0.95) - 1] / 1000,
        "delivery": sum(r["host_delivery_us"] for r in rows) / len(rows) / 1000,
    }


def capture(port, guard, image, count):
    sys.path.insert(0, str(ROOT))
    from firmware.device import Device

    sha = hashlib.sha256(image.read_bytes()).hexdigest()
    device = Device(port)
    try:
        board, _ = device.info()
        if (
            board.get("target") != "esp32s3"
            or board.get("protocol") != 1
            or board.get("model_sha256") != sha
        ):
            raise RuntimeError("Expected the selected model image on an ESP32-S3.")
        sampling = device.sampling(0, 62, 0, 100, guard)
        config = device.configure()
        board, _ = device.info()
        rows = []
        for i, prompt in enumerate(prompts(guard)):
            r = device.generate(prompt, 27433 if guard else 42060 + i, count, stop_eos=False)
            rows.append(
                {
                    k: r[k]
                    for k in (
                        "seed",
                        "decode_us",
                        "ttft_us",
                        "host_delivery_us",
                        "prefill_us",
                        "tokenize_us",
                        "latency_us",
                    )
                }
            )
            rows[-1]["ids_sha256"] = digest(r["ids"])
    finally:
        device.serial.close()
    return {
        "name": "booltree30",
        "tokens_per_prompt": count,
        "board": board,
        "config": config,
        "sampling": sampling,
        "runs": rows,
    }


def compare(series, exe, image):
    settings = series["sampling"]
    guard = settings.get("guard", 0)
    requests = "".join(
        f"{row['seed']} {series['tokens_per_prompt']} {settings['temperature']} {guard} {prompt}\n"
        for row, prompt in zip(series["runs"], prompts(guard), strict=True)
    )
    reply = subprocess.check_output(
        [exe.resolve(), image, str(settings["index"]), "sample"], input=requests.encode()
    )
    for i, (line, row) in enumerate(zip(reply.splitlines(), series["runs"], strict=True)):
        if digest(list(map(int, line.split()))) != row["ids_sha256"]:
            raise ValueError(f"{series['name']} differs at prompt {i}, guard={guard}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="Serial port. Omit to read archived measurements.")
    parser.add_argument("--tokens", type=int, choices=(128, 256), help="Tokens per opening (board default 128)")
    parser.add_argument("--guard", action="store_true", help="Use the separate guarded workload")
    parser.add_argument("--out", type=Path, help="New file for a board run")
    parser.add_argument("--reference", type=Path, help="Compare token IDs with compiled reference.cpp")
    args = parser.parse_args()
    image = ROOT / "models" / "booltree30.q8"
    if args.port:
        if args.out and args.out.exists():
            parser.error("Choose a new output file.")
        runs = [capture(args.port, args.guard, image, args.tokens or 128)]
    else:
        if args.out:
            parser.error("--out requires --port.")
        runs = json.loads((HERE / "hardware.json").read_bytes())
        if args.tokens:
            runs = [r for r in runs if r["tokens_per_prompt"] == args.tokens]
        if args.guard:
            runs = [r for r in runs if r["sampling"].get("guard")]
    print("Guard   Per prompt   Tokens   Tokens/s   p50 ms   p95 ms   Text received ms")
    for series in runs:
        result = summarize(series)
        if args.reference:
            compare(series, args.reference, image)
        guard = "on" if series["sampling"].get("guard") else "off"
        print(
            f"{guard:<5} {series['tokens_per_prompt']:>12} {result['tokens']:>7} {result['tps']:>10.2f}"
            f" {result['p50']:>8.3f} {result['p95']:>8.3f} {result['delivery']:>18.1f}"
        )
    if args.reference:
        print("All generated token sequences matched.")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(runs, file, indent=2)
            file.write("\n")


if __name__ == "__main__":
    main()
