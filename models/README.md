# Inside Booltree TinyStories 30M

[Setup](../README.md) · [Weights](booltree30.q8) · [Image manifest](booltree30.q8.json) · [Parameter checks](../benchmarks/parameters.json)

Atomic Deep trained one sparse language model on TinyStories. Each step reads **1,820 bytes from a 6.54 MB ternary table**. Two rows add local context to the input. Two small matrices, called experts, transform the hidden state after the first and second transformer blocks. We compare this model with the original TinyStories-33M in the [quality evaluation](../README.md#story-quality).

## What counts toward 30M?

| Learned component | Shape or formula | Parameters |
| --- | --- | ---: |
| Input embedding | 2,048 × 64 | 131,072 |
| Blocks 1, 2, 3 and 5 | 4 × (4 × 64² + 2 × 64 × 128 + 2 × 64) | 131,584 |
| Block 4 | 4 × 64² + 2 × 64 × 48 + 2 × 64 | 22,656 |
| Final RMS normalization | 64 | 64 |
| Group and leaf projections | (64 + 2,048) × 64 | 135,168 |
| Two context banks | (73,728 + 131,072) × 64 | 13,107,200 |
| Two expert banks | 2 × 2,048 × 64 × 64 | 16,777,216 |
| **Total** | **420,544 network + 29,884,416 table** | **30,304,960** |

The count covers jointly trained scalars. It excludes the separately fitted [output calibration](#output-calibration), routing indices, quantization scales, tokenizer, spelling dictionary and runtime storage.

### Which rows are used?

1. [Context lookup](../core/sparse.h) hashes the most recent two and three token IDs, including the current token. Starting at zero, each step XORs in one ID from newest to oldest and multiplies by `0x9e3779b1` modulo 2³². The high 17 bits select a row. The two-token bank scales the index by 9/16 and rounds down. ID 0 resets history and missing IDs use 2048.
2. [Expert routing](../core/story.cpp) uses the previous token after block 1 and the current token after block 2. Each selected 64 × 64 matrix acts on the RMS-normalized hidden state. The result adds back into that state.
3. Each expert bank gives 32 frequent tokens eight experts apiece. The other member of the token pair selects one of the eight by hash. Another 1,760 tokens have a dedicated expert each. The remaining 256 tokens share 32 experts in groups of eight. The routing table uses token frequencies from the first 30 million training tokens.

### How much does each bank contribute?

We disabled one bank at a time and measured cross-entropy on 214,363 validation targets in independent 256-token chunks. These tests used the FP32 network and ternary table without output calibration or sampling. Lower loss is better.

| Bank | Parameters | Routes visited in the final stage | Loss with bank disabled, nats/token |
| --- | ---: | ---: | ---: |
| Two-token context | 4,718,592 | 73,656 / 73,728 | 1.982 |
| Three-token context | 8,388,608 | 131,072 / 131,072 | 1.910 |
| Previous-token experts | 8,388,608 | 2,048 / 2,048 | 2.082 |
| Current-token experts | 8,388,608 | 2,048 / 2,048 | 3.391 |

Loss was **1.800** with all four banks active, **2.296** without either context bank, **4.254** without either expert bank and **4.759** without the entire table. Shuffling rows within context banks and whole matrices within expert banks raised loss to **6.010**. The [packed test scores](../benchmarks/quality.json) use full stories and rolling context.

The [parameter audit](../benchmarks/parameters.json) replayed the first 2,000 batches of the final stage at the selected checkpoint without updating the weights. Across 43,025,589 training targets, **30,248,768** parameters received a nonzero gradient at least once, including 29,837,376 in the table. Across 15,000 training steps, 30,186,634 parameters changed beyond the effect of AdamW decay.

## Packing and board memory

Each 64-weight row uses 13 bytes of ternary digits and one scale byte. Digits 0, 1 and 2 represent −1, 0 and +1. Each byte stores five digits, least significant first, except the last which stores four. The scale is the unsigned scale byte divided by 4,096. Each step selects 130 rows, or 8,320 ternary weights.

| Part of the image | Bytes |
| --- | ---: |
| Context and expert banks | 6,537,216 |
| Network including scales and norms | 447,936 |
| Expert routing indices | 4,096 |
| Calibration coefficients and frequency classes | 1,008 |
| Headers, byte-level BPE, leaf order and dictionary | 283,192 |
| **Total image** | **7,273,448** |
| **Free in the 0x6f0000-byte flash partition** | **1,048** |

The firmware copies the image to PSRAM and reserves 110,592 bytes there for attention. The [saved board run](../benchmarks/example.json) reported 996,884 bytes of free PSRAM. On that ESP32-S3, 166,592 bytes of projections and 110,592 bytes of key and value data for all ten attention heads fit in internal SRAM. The two cores split each layer’s heads and each expert’s output rows.

Each layer has two 32-channel heads. The attention windows span 64, 64, 128, 256 and 256 positions in order. The network uses rotary positions, pre-layer RMS normalization and ReLU. Dense matrices use signed 8-bit weights and one FP32 scale per row. Norm weights remain FP32. Keys and values use separate scales per head and position.

## Training

The [corpus manifest](corpus.json) covers all four training shards of Ronen Eldan and Yuanzhi Li’s [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64), distributed under [CDLA-Sharing-1.0](https://huggingface.co/datasets/roneneldan/TinyStories/blob/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/README.md). See the [paper](https://arxiv.org/abs/2305.07759).

Of 2,119,719 rows, 230 were empty, 320,241 were duplicates, six matched validation stories and 48 matched test stories. Matching used SHA-256 of stripped UTF-8 text. Near duplicates may remain. The 1,799,194 retained stories provided 451,616,229 next-token targets.

### Foundation

We initialized a three-layer, 64-channel transformer from earlier TinyStories training and added four random context banks. Each full pass shuffled 256-target windows without replacement in 13,783 batches of 128, repeating the first 25,115 targets to fill the last batch. Extra steps sampled individual stories with masked padding. Three quarters started at story boundaries.

| Pass | Layers × feedforward width | Seed | Peak network / table learning rate | Extra steps | Teacher share |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 3 × 96 | 71933 | 0.00045 / 0.00048 | 3,500 | 0% |
| 2 | 3 × 96 | 83021 | 0.00042 / 0.00012 | 4,000 | 40% |
| 3 | 4 × 128 | 102351 | 0.00100 / 0.00013 | 4,000 | 0% |
| 4 | 4 × 128 | 120137 | 0.00056 / 0.000095 | 4,000 | 40% |

Pass three widened the feedforward layers with zero output weights for the new units and added an identity residual block. Each pass used 350 warmup steps and cosine decay to 30% of peak, then 6% after adaptation.

### Expert training

Starting at step 17,783 of pass four, we replaced the six-token context bank with current-token experts, then the four-token bank with previous-token experts. The next stage copied the learned matrices into frequency-based routes. The final stage shortened the first three attention windows and inserted an identity block with 48 feedforward units before the last block.

| Stage | Seed | Peak network / table learning rate | Teacher share | Selected / planned steps |
| --- | ---: | --- | ---: | ---: |
| Current-token experts | 134149 | 0.00058 / 0.00010 | 45% | 10,000 / 11,500 |
| Both expert banks | 154927 | 0.00057 / 0.00011 | 50% | 10,000 / 11,500 |
| Frequency routing | 178511 | 0.00050 / 0.000085 | 55% | 9,500 / 11,000 |
| Five blocks | 193757 | 0.00075 / 0.000073 | 51% | 15,000 / 15,500 |

Each batch contained 96 windows of 256 targets. One batch in four used shuffled windows from the packed corpus. The others sampled individual stories, starting half at the beginning and the rest at random valid offsets. Padding contributed no loss. Each stage used 300 warmup steps and cosine decay to 6% of peak. The checkpoint with the lowest validation loss supplied the next stage or the published weights.

In both tables, teacher share is the weight of soft-target cross-entropy from a frozen 5.32M-parameter TinyStories model trained by Atomic Deep. The remaining loss used true tokens. Both terms covered the group and the children of the observed group at temperature one.

Training used PyTorch 2.11 with BF16 autocast on an RTX 5090. AdamW used betas (0.9, 0.95), weight decay 0.07 and gradient norm clipping at 1 for the network. Table weights used betas (0.9, 0.999) and decay 0.2. For each forward pass, we rounded the row’s mean absolute weight times 6,144 and clamped it to 1–255 for the scale byte. Dividing by the decoded scale, rounding and clipping produced ternary weights. A straight-through estimator propagated gradients to latent FP32 weights.

### Output calibration

The [output head](../core/context_head.h) adjusts group and conditional leaf scores using story position, recent counts, distance, matching context and token frequency. It stores signed 8-bit coefficients in **480 slots including padding**, plus **528 bytes** of two-bit frequency classes from the first 100 million training tokens. Position slopes use units of 1/1,024 and additive shifts use 1/64.

NumPy `default_rng(743928)` sampled 2,200 training stories without replacement. The first 1,600 supplied 402,571 fitting targets and the other 600 supplied 151,513 development targets. We froze the packed network, shuffled once with MT19937 seed 913 and trained the zero-initialized coefficients for three passes of cross-entropy on its logits. AdaGrad used summed gradients in batches of 128, learning rate 0.083, L2 gradient coefficient 0.001 and denominator `sqrt(accumulated_squared_gradient + 0.04)`.
