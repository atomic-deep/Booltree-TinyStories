"""USB serial client for the TinyStories firmware."""

import time


def fields(parts):
    result = {}
    for part in parts:
        key, value = part.split("=", 1)
        if key != "mac":
            result[key] = int(value) if value.isdigit() and not key.endswith("sha256") else value
    return result


class Device:
    def __init__(self, port, timeout=300):
        import serial

        self.timeout = timeout
        self.buffer = bytearray()
        self.serial = serial.Serial(baudrate=2_000_000, timeout=0.2, write_timeout=4)
        self.serial.port = port
        self.serial.dtr = self.serial.rts = False
        self.serial.open()
        try:
            self.serial.reset_input_buffer()
        except Exception:
            self.serial.close()
            raise

    def send(self, command):
        if len(command) >= 2048 or not command.isascii() or not command.isprintable():
            raise ValueError("Expected one printable ASCII command.")
        self.serial.write((command + "\n").encode("ascii"))

    def read(self, timeout=None):
        until = time.monotonic() + (timeout or self.timeout)
        while time.monotonic() < until:
            if b"\n" not in self.buffer:
                if len(self.buffer) > 65536:
                    raise RuntimeError("Oversized serial frame.")
                self.buffer += self.serial.read(max(1, min(self.serial.in_waiting, 4096)))
                continue
            line, _, self.buffer = self.buffer.partition(b"\n")
            parts = line.decode("ascii", "replace").split()
            if len(parts) < 2 or parts[0] != "BT" or parts[1] == "ready":
                continue
            if parts[1] == "error":
                raise RuntimeError("Firmware error: " + " ".join(parts[2:]))
            return parts[1], parts[2:]
        raise TimeoutError("No reply from Booltree firmware.")

    def info(self):
        for attempt in range(3):
            self.send("info")
            try:
                kind, parts = self.read(1.5)
                if kind != "info":
                    raise RuntimeError("Expected board information.")
                board = fields(parts)
                kind, parts = self.read(1.5)
                if kind != "memory":
                    raise RuntimeError("Expected memory information.")
                return board, fields(parts)
            except TimeoutError:
                if attempt == 2:
                    raise

    def configure(self):
        self.send("config 1 166592")
        kind, parts = self.read(3)
        if kind == "memory":
            kind, parts = self.read(3)
        settings = fields(parts)
        if kind != "config" or settings.get("cache_bytes") != 166592 or settings.get("fast") != 1:
            raise RuntimeError("Expected vector inference with the projection cache.")
        return settings

    def sampling(self, index, temperature, min_p, top_p, guard=False):
        self.send(f"sampling {index} {temperature} {min_p} {top_p}" + (" 1" if guard else ""))
        kind, parts = self.read(5)
        settings = {"index": index, "temperature": temperature, "min_p": min_p, "top_p": top_p}
        if guard:
            settings["guard"] = 1
        if kind != "sampling" or fields(parts) != settings:
            raise RuntimeError("Board did not confirm the requested sampling settings.")
        return settings

    def generate(self, prompt, seed, count, stop_eos=True):
        if not prompt.strip() or len(prompt) > 1023 or not 0 <= seed < 2**32 or not 1 <= count <= 256:
            raise ValueError("Invalid prompt, seed or token count.")
        row = {"prompt": prompt, "seed": seed, "ids": [], "latency_us": []}
        start = time.perf_counter_ns()
        self.send(f"run {seed} {count} {2 if stop_eos else 0} {prompt}")
        while True:
            kind, parts = self.read(5 if "text" in row else self.timeout)
            if kind == "text":
                row["host_delivery_us"] = (time.perf_counter_ns() - start) // 1000
                decoded = bytes.fromhex(parts[0])
                row.update(text=decoded.decode("utf-8", "replace"), decoded_bytes=len(decoded))
            elif kind == "timing":
                row.update(fields(parts))
            elif kind == "input":
                row["input_ids"] = list(map(int, parts))
            elif kind == "memory":
                row["memory"] = fields(parts)
            elif kind == "token":
                token, duration = map(int, parts)
                if not 0 <= token < 2048 or duration <= 0 or len(row["ids"]) >= count:
                    raise RuntimeError("Invalid token or latency.")
                row["ids"].append(token)
                row["latency_us"].append(duration)
            elif kind == "done":
                break
            else:
                raise RuntimeError(f"Unexpected generation message {kind}.")
        ids = row["ids"]
        if stop_eos and 0 in ids:
            count = ids.index(0) + 1
        if (
            len(ids) != count
            or "text" not in row
            or not row.get("input_ids")
            or row["input_ids"][0] != 0
            or any(
                type(row.get(k)) is not int or row[k] < 0
                for k in ("tokenize_us", "prefill_us", "decode_us", "ttft_us")
            )
            or not 0 <= row["decode_us"] - sum(row["latency_us"]) <= 1000
        ):
            raise RuntimeError("Incomplete or inconsistent generation.")
        row["eos_count"] = ids.count(0)
        return row
