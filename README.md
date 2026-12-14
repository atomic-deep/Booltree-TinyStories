# Booltree TinyStories 30M on ESP32-S3

**Atomic Deep** · [Speed](#esp32-s3-benchmarks) · [Other projects](#tinystories-on-esp32-s3) · [Quality](#story-quality) · [Try the demo](#try-the-demo) · [Flash a board](#flash-a-board) · [Model notes](models/README.md)

**900+ tokens per second on an ESP32-S3.** Across 20 openings, Booltree decoded **925–952 tokens/s** in 128-token runs with Word guard off. Speed varies with the opening, generation length and Word guard setting.

Atomic Deep’s 30.3-million-parameter model runs entirely on the chip with 8 MiB of PSRAM. Trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), it turns a line you type in the browser into a short story. For each token, Booltree picks **two of 4,096 learned matrices** and splits the work across both cores.

![Six ESP32-S3 generations. Lily dreams of flying or meeting a rabbit depending on the seed. Mia discovers a crab and Tom unwraps a birthday gift.](docs/demo.gif)

**Six runs, four openings.** These handpicked examples play at actual speed with pauses between runs. The computer received each continuation in **47–70 ms** with Word guard on. [Replay the prompts and seeds](#replay-the-gif) · [View a still image](docs/interface.png)

Across the four [benchmark workloads](#esp32-s3-benchmarks), average decode speeds ranged from **745 to 936 tokens/s**. The [quality evaluation](#story-quality) compares Booltree with the original TinyStories-33M on 1,000 held-out stories.

## How a token moves through Booltree

![Two hashed context lookups, two token-selected experts in a five-layer transformer and a two-level output head](docs/routing.svg)

Of **30,304,960 parameters**, 29,884,416 live in sparse memory and 420,544 in the transformer, embeddings and output head. One [7,273,448-byte image](models/booltree30.q8.json) holds the weights, routing map, output calibration, tokenizer and spelling dictionary.

1. **Look up the local context.** Hash the last two and three token IDs into separate tables. Add the two selected 64-channel vectors to the current token embedding.
2. **Choose two experts.** After the first layer, the previous token selects a 64 × 64 matrix. After the second, the current token selects another. Common tokens can choose among eight matrices using their neighbour. Both updates use ternary weights.
3. **Follow the story.** Five layers attend to windows of 64, 64, 128, 256 and 256 positions. The cores split each projection and run the two attention heads in parallel.
4. **Select a token.** Score 64 groups, sample one, then score its 32 children. Both levels adjust their scores using recent token history. This takes 96 logits for a 2,048-token vocabulary with Word guard off. Word guard can inspect up to four groups.

[Memory layout and training](models/README.md) · [Ternary lookup](core/sparse.h) · [Attention](core/story.cpp) · [S3 vector kernel](core/story_dot.S)

## ESP32-S3 benchmarks

![128-token runs ranged from 925 to 952 tokens/s with Word guard off and 806 to 836 with it on. The lines show median latency by token position.](docs/speed.svg)

| Word guard | Openings × tokens | Decode tokens/s | p50 / p95 per token | Mean first token | Mean text received |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 20 × 128 | **936.00** | 1.083 / 1.212 ms | 8.46 ms | 151 ms |
| On | 12 × 128 | **819.75** | 1.221 / 1.485 ms | 10.95 ms | 173 ms |
| Off | 20 × 256 | **841.54** | 1.213 / 1.381 ms | 8.47 ms | 324 ms |
| On | 12 × 256 | **745.31** | 1.349 / 1.651 ms | 10.96 ms | 365 ms |

Decode speed includes sampling and updating the network after every selection. It excludes prompt processing and USB delivery. The final column includes both. Each rate is an average over the indicated workload. The prompt sets differ between guard settings. The GIF shows shorter runs of 31–48 tokens.

We measured these results on a [Freenove ESP32-S3 WROOM](https://docs.freenove.com/projects/fnk0085/en/latest/fnk0085/codes/C/Preface.html) with 8 MiB flash and 8 MiB octal PSRAM at 80 MHz. Both cores ran at 240 MHz. All **12,288** generated token IDs matched the host implementation. [Raw board timings](benchmarks/hardware.json) · [Methods and reproduction](docs/benchmarks.md)

The first command summarizes the archived timings. To reproduce the headline workload on a [flashed board](#flash-a-board), stop the web server and run the second command with your serial port. The third measures longer runs with Word guard on.

```sh
python benchmarks/run.py
python benchmarks/run.py --port COM3 --tokens 128 --out runs/raw128.json
python benchmarks/run.py --port COM3 --guard --tokens 256 --out runs/guard256.json
```

## TinyStories on ESP32-S3

To match the opening and output length used by the InsiderLLM fork of esp32-ai, we ran *Once upon a time* **three times for 200 tokens each**. We turned Word guard off. Booltree averaged **889.71 tokens/s** during decode and **841.14 tokens/s** from sending the prompt to receiving the complete text over USB.

![Reported tokens per second for 200-token runs. Booltree 30M through USB receipt, 841.14. InsiderLLM 28.9M, 22.61. slvDev 28.9M, 9.88. NanoMind-S3 15.2M, 2.96.](docs/throughput.svg)

We measured Booltree on our board. The other figures come from [slvDev](https://github.com/slvDev/esp32-ai/blob/52ebcbbd905270592c1d415efd1128d04d0fa365/firmware/esp32_tinystories/README.md#measured), [InsiderLLM](https://github.com/msb-msb/esp32-ai/blob/de36e9c4ef50b94f9e0a7d515382d68c2407aac8/README.md#build-progression) and [NanoMind-S3](https://github.com/imFARSI/NanoMind-S3/blob/c8a4f8e1c325fe7a4c3a99aacfe54289090fe9aa/README.md). Tokenizers, active weights, sampling and timing differ, so the rates describe each setup as tested. [Compare test conditions and repeat the Booltree runs](docs/benchmarks.md#200-token-comparison)

## Story quality

We measured how well each model predicted the next token in the same 1,000 held-out stories. Scoring in bits per UTF-8 byte lets us compare models with different tokenizers. Lower is better.

![TinyStories-33M scored 0.524 bits per byte and Booltree 30M scored 0.722. Lower is better.](docs/quality.svg)

Booltree 30M scored **0.722 bits per byte**. The original [TinyStories-33M](https://huggingface.co/roneneldan/TinyStories-33M) scored **0.524**, leaving a **38% gap**.

In a blind AI review of 20 openings, TinyStories-33M scored higher on 17, with three ties. See the [unedited continuations and ratings](docs/continuations.md) and [full benchmark results and methods](docs/benchmarks.md#compare-language-models).

## Try the demo

Clone the repository and start the local interface with Python 3.10 or newer.

```sh
git clone https://github.com/atomic-deep/Booltree-TinyStories.git
cd Booltree-TinyStories
python web/server.py --open
```

Without a serial port, the [local page](http://127.0.0.1:8787/) shows a [saved response](benchmarks/example.json) from the board. You can inspect the story, settings and timing without installing dependencies. Stop the server with Ctrl+C before starting a live session.

## Flash a board

The supplied firmware targets an **ESP32-S3 with 8 MiB octal PSRAM and 8 MiB flash**. Check your board’s module, flash mode and UART wiring. Connect a data cable to the USB-to-UART port. Communication uses UART0 at 2,000,000 baud. The firmware needs no SD card, network connection or cloud service.

1. Install [ESP-IDF 5.5.5 for ESP32-S3](https://docs.espressif.com/projects/esp-idf/en/v5.5.5/esp32s3/get-started/index.html). Open its activated terminal in this directory.
2. Identify your serial port with the commands below. Replace `COM3` with that port throughout, such as `/dev/ttyUSB0` on Linux. Close any serial monitor.
3. Check the [memory settings](firmware/sdkconfig.defaults) and back up any firmware you want to keep. Flashing writes the bootloader, partition table, app and model. The model starts at `0x110000`.

```sh
python -m pip install -r requirements.txt
python -m serial.tools.list_ports -v
idf.py -C firmware build
idf.py -C firmware -p COM3 flash
python web/server.py --port COM3 --open
```

The build verifies the image size and SHA-256. The board checks the image again at startup. Once flashed, the model persists across power cycles. The local server needs only pyserial and listens on [127.0.0.1:8787](http://127.0.0.1:8787/).

### Replay the GIF

On a fresh live page, choose **Recommended** and leave **Word guard** on. Click **Example** twice to reach the first opening below, then once for each new opening. Enter the token limit and a seed, then click **Generate on ESP32**. For the first two rows, change only the seed and generate again.

| Story opening | Token limit | Seeds in order |
| --- | ---: | --- |
| It was time for bed. Lily hugged her teddy bear. | 80 | `2138`, `2242` |
| That night, Lily had a dream. | 48 | `4622`, `4886` |
| One sunny day, Mia was walking along the beach. | 48 | `1156` |
| It was Tom's birthday. His dad gave him a big box. | 48 | `5356` |

We used browser automation to repeat the clicks and keystrokes. The ESP32-S3 generated all six continuations over USB. Every token ID matched the host implementation. For a broader sample, see the [20 evaluation openings and their continuations](docs/continuations.md).

### Reproduce the screenshot

For the [128-token screenshot](docs/interface.png), click **Example** once on a fresh live page. Choose **Recommended**, enable **Word guard**, set the limit to **128** and enter seed **27433**. Click **Generate on ESP32**.

> Lucy heard a frog singing outside her window.

The [saved continuation](benchmarks/example.json) ends with the frog asking Lucy to sing along. Unlock the seed for a new continuation or enter your own one-line opening in printable ASCII. The browser presents the complete story when the board reaches the end token or the selected limit.

**Word guard** checks spelling, favors topics in the opening and discourages repeated phrases. Stories can still change characters, repeat or end abruptly. Review them before sharing with children.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| **Saved example** | Restart the server with `--port` followed by your board's serial port. |
| **Disconnected** | Check the UART socket, close serial monitors, reset the board and click **Reconnect**. Check support for 2 Mbaud. |
| Boot or model failure | Verify octal PSRAM and flash capacity. The full flash command writes the weights. An app-only flash skips them. |
| Slower decoding | Inspect the benchmark configuration. Our board reported `parallel=1` and `cached_heads=10`. Longer contexts also take more time. |
| The page won't open | Add `--http-port 8788` to use a different local port. |

[Model notes](models/README.md) · [Benchmarks](docs/benchmarks.md) · [Apache 2.0 license](LICENSE) · [Geist font license](web/geist-license.txt)
