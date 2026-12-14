# Reproducing the measurements

[Setup](../README.md#flash-a-board) · [Board data](../benchmarks/hardware.json) · [Quality data](../benchmarks/quality.json) · [Parameter audit](../benchmarks/parameters.json)

## What the browser measures

<img align="right" width="225" src="device.png" alt="Live mobile view of the ESP32-S3 model, firmware digest, sampling and latency details">

Click **ESP32-S3** to see the model digest, firmware digest, settings and timing. In the [frog example](../benchmarks/example.json), the board processes 10 input IDs, then selects 128 more in 155.412 ms. Divide 128 by 0.155412 to get the displayed 823.6 tokens/s.

The first token takes 7.8 ms including the opening. The computer receives the whole text after 170 ms. The browser displays one complete response at a time.

For repeatable output, keep the opening, model, seed, token limit and sampler settings identical. Word guard reserves enough room to finish a word. Changing the limit can change early choices.

<br clear="right">

## Decode speed

Run from the repository root. The first command summarizes the four archived workloads without opening a port. The others measure a connected board. Stop the web server and serial monitor first.

```sh
python benchmarks/run.py
python benchmarks/run.py --port COM3 --out runs/raw128.json
python benchmarks/run.py --port COM3 --guard --out runs/guard128.json
python benchmarks/run.py --port COM3 --tokens 256 --out runs/raw256.json
python benchmarks/run.py --port COM3 --guard --tokens 256 --out runs/guard256.json
```

Replace `COM3` with your port. Each command checks the resident model SHA-256 and refuses to overwrite an existing result. The benchmark records the firmware's ELF SHA-256, which can vary between build directories. The [model digest](../models/booltree30.q8.json) identifies the exact weight image.

### Test setup

We tested one Freenove ESP32-S3 WROOM, chip revision 0.2, at 240 MHz with 8 MiB flash and 8 MiB octal PSRAM configured at 80 MHz. ESP-IDF v5.5.5 used UART0 at 2 Mbaud. The board ran both attention heads in each layer in parallel, staged 166,592 projection bytes and cached all ten sets of keys and values in internal SRAM. Check `parallel`, `cached_heads` and `projection_bytes` in a new run. The worker sleeps between requests.

All four workloads use temperature 0.62, Top P 1.0 and Min P 0. The [20 unguarded openings](../benchmarks/prompts.txt) use seeds 42060 through 42079 in order. The [12 guarded openings](../benchmarks/guarded.txt) use seed 27433 for each. Different openings prevent a direct estimate of guard overhead.

Before each opening the board resets the state, tokenizes and processes the prompt. It then selects exactly 128 or 256 new tokens, consuming each selection including the last one. The benchmark continues past the end-of-story token. The browser stops at that token or the selected limit. Each recorded ID digest covers the generated sequence as little-endian unsigned 16-bit integers.

- **Decode tokens/s** divides all generated tokens by the sum of board decode times for the workload. Sampling, the Word guard if enabled, and state updates count. Prompt processing and USB delivery fall outside this interval.
- **p50 and p95** use nearest-rank percentiles across all single-token measurements. The [plot](speed.svg) shows median latency by position across the 128-token runs.
- **First token** starts at tokenization and ends when the board selects its first token.
- **Text received** starts when the computer sends the request and ends when it reads the complete text. The remaining diagnostic frames arrive afterward.

## 200-token comparison

The [ESP32-S3 project comparison](../README.md#tinystories-on-esp32-s3) uses a separate fixed-length run. We repeated *Once upon a time* three times on the same board and firmware as the four workloads above. Each request resets the story. We used seed 42060, temperature 0.62, Top P 1, Min P 0 and Word guard off.

| Request | Decode (µs) | Request to complete text (µs) |
| --- | ---: | ---: |
| 1 | 224,803 | 237,603 |
| 2 | 224,773 | 237,945 |
| 3 | 224,800 | 237,768 |

Divide 600 tokens by the sum of each column in seconds to get **889.71 decode tokens/s** and **841.14 tokens/s through text receipt**. The latter includes tokenization, prompt processing and USB transfer. The firmware sends the whole text in one batch before sending diagnostics. Each run reached the end token at selection 189 and continued to 200 for timing. All three sequences matched the host, with SHA-256 `8558d9b0f6ccf11cac7510858e25ca316647cee85b36d789912bd9cd1a5095be` over the 200 little-endian 16-bit IDs.

To repeat the measurement, run this Python snippet from the repository root with pyserial installed and the web server stopped. Replace `COM3` with the board’s port.

```python
from firmware.device import Device

board = Device("COM3")
try:
    board.sampling(0, 62, 0, 100, False)
    board.configure()
    for _ in range(3):
        run = board.generate("Once upon a time", 42060, 200, stop_eos=False)
        print(run["decode_us"], run["host_delivery_us"])
finally:
    board.serial.close()
```

### Reading the other projects’ results

| Project | Model | Tokens/s | What the rate covers |
| --- | --- | ---: | --- |
| Atomic Deep Booltree | **30.3M** sparse | **841.14** | 3 × 200, from request to USB text receipt |
| [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai/blob/52ebcbbd905270592c1d415efd1128d04d0fa365/firmware/esp32_tinystories/README.md#measured) | 28.9M per-layer embeddings | 9.88 | 200, serial attached |
| [InsiderLLM fork of esp32-ai](https://github.com/msb-msb/esp32-ai/blob/de36e9c4ef50b94f9e0a7d515382d68c2407aac8/README.md#build-progression) | Same 28.9M model | 22.61 | 3 × 200, greedy generation with serial output |
| [NanoMind-S3](https://github.com/imFARSI/NanoMind-S3/blob/c8a4f8e1c325fe7a4c3a99aacfe54289090fe9aa/README.md) | 15.2M dense INT4 | 2.54–2.96 | Reported range, 2.96 for the 200-token run |

[slvDev](https://github.com/slvDev/esp32-ai/blob/52ebcbbd905270592c1d415efd1128d04d0fa365/firmware/esp32_tinystories/README.md#measured) reports 94.9 ms of compute per token and 9.88 tokens/s with serial attached. The [InsiderLLM fork](https://github.com/msb-msb/esp32-ai/blob/de36e9c4ef50b94f9e0a7d515382d68c2407aac8/README.md#build-progression) uses the same weights and reports 22.61 tokens/s with greedy selection and the display off. Its timed loop skips prompt processing. Booltree samples tokens and includes prompt processing in its USB rate. [NanoMind-S3](https://github.com/imFARSI/NanoMind-S3/blob/c8a4f8e1c325fe7a4c3a99aacfe54289090fe9aa/README.md) reports 200 tokens in 67.56 seconds for its INT4 run.

Two other projects use the much smaller `stories260K` model on ESP32-S3. [DaveBben/esp32-llm](https://github.com/DaveBben/esp32-llm/blob/934dab4d242d259abd88678488ea3b62d4fca601/README.md#optimizing-llama2c-for-the-esp32) reports 19.13 tokens/s with 2 MB of PSRAM. [Dhruv Kotian’s ESP32-S3 runtime](https://github.com/dhruvkotian/esp32s3-llm-runtime/blob/5ddb9336cdbbd22c9d83a06f350c762a5c8e3fc0/README.md#benchmark-results) reports 145.31 decode tokens/s for the dense model with 128 input and 128 output tokens, and 211.25 tokens/s for a 24-token top-1 mixture-of-experts run with 8 MB of PSRAM.

These are independently reported results. A token can represent different amounts of text across vocabularies, and stored parameters do not indicate how many weights the chip reads per token. The rates alone cannot establish an engine speedup or story quality.

## Check the engine without a board

Python 3.10+ suffices for the standard tests. The native checks require a C++17 compiler with thread support. We used Zig 0.14.1 as the C++ compiler. On Windows, use `zig c++` or another available compiler and append `.exe` to the executable paths.

```sh
python -m unittest discover -s tests
c++ -std=c++17 -O3 -ffp-contract=off -pthread -Icore tests/cache.cpp core/bt.cpp core/story.cpp core/focus.cpp -o cache-test
./cache-test
c++ -std=c++17 -O3 -ffp-contract=off -pthread -Icore benchmarks/reference.cpp core/bt.cpp core/story.cpp core/focus.cpp -o reference
python benchmarks/run.py --reference ./reference
```

The cache test checks 4,096 memory lookups and all 4,096 expert matrices against scalar implementations and compares 4,608 selections and hidden states across nine cache layouts, including wraparound. It compares parallel attention with sequential attention. The final command verifies the ID digests for 64 board runs, 12,288 generated IDs in total. To check a fresh board run, combine `--reference` and `--port`. Floating-point differences between targets can affect sampling.

## Compare language models

All runs use the same 1,000 held-out stories. Lower bits per byte means better prediction.

| Model or configuration | Bits per UTF-8 byte |
| --- | ---: |
| Original TinyStories-33M | 0.524 |
| **Booltree 30M** | **0.722** |
| Raising-an-llm 30M base | 1.218 |
| Booltree 30M (context and expert banks disabled) | 1.792 |

The Raising-an-llm checkpoint belongs to a separate model family and contains 26.16M unique weights. In the [blind review](continuations.md), Booltree scored higher than this checkpoint on all 20 openings. The [raw results](../benchmarks/quality.json) include exact losses and weight hashes.

### Reproduce the scores

The [quality script](../benchmarks/quality.py) reads local files. Install `tokenizers==0.22.2` in a separate Python environment for Booltree. For the optional references we used PyTorch 2.8.0 and Transformers 4.57.3 in FP32 on CPU.

1. Save [TinyStories-valid.txt](https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories-valid.txt) under `runs/` with original line endings. The script checks the first 1,616,583 bytes.
2. For [TinyStories-33M](https://huggingface.co/roneneldan/TinyStories-33M/tree/2ad0a164221b7c4d21cac7c46aec74f6f98dbfc8), place `pytorch_model.bin`, `config.json`, `tokenizer.json`, `tokenizer_config.json` and `special_tokens_map.json` in `runs/TinyStories-33M/`.
3. For [Raising-an-llm/tinystories-30m-base](https://huggingface.co/Raising-an-llm/tinystories-30m-base/tree/fa683c937f4be9241759d53b5bb1e0ebd662e3cb), place `model.safetensors`, `config.json` and `tokenizer.json` in `runs/raising30/`.

```sh
python benchmarks/quality.py runs/TinyStories-valid.txt --reference ./reference
python benchmarks/quality.py runs/TinyStories-valid.txt --reference ./reference --disable-memory
python benchmarks/quality.py runs/TinyStories-valid.txt --base runs/TinyStories-33M
python benchmarks/quality.py runs/TinyStories-valid.txt --raising runs/raising30
```

The second command zeros both context banks and both expert banks in a temporary copy. It retains the dense weights and output calibration. The full checkpoints are only needed on the computer for their own comparisons.

The first 1,000 complete stories form the validation split. Stories 1,001–2,000 form a test split reused across experiments. Each stripped story begins with a start token. We score every true next token through one final end token at temperature one, without sampling filters. Booltree uses attention windows of 64, 64, 128, 256 and 256 positions, with output calibration based on recent history. The two reference models use their full available contexts. We disable NFKC normalization for Raising-an-llm so all stories round-trip to the same bytes. Default normalization changes one story.

The three tokenizers yield different target counts. We divide total negative log likelihood in nats by the same 797,226 UTF-8 text bytes and by ln(2). Lower bits per byte means better next-token prediction on the held-out text. For a separate check of narrative continuity, [read the 60 continuations](continuations.md).
