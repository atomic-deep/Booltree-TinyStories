"""Score local copies of the pinned TinyStories validation file and model weights."""

import argparse
import hashlib
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX_SHA = "d477f87554110cd9023596e2beda1218c358df13a9c6ae872b283403d8ac6ca4"
TOKEN_SHA = "05e3c73e4f955a7a1ff68afc7564a01f012f4b2273a6a9ac94f1350cf0622362"
BASE_SHA = "41316d3bad3cf7766cbc36443a71c5ef05321a1c4fa14855df537998c6dad302"
RAISING_SHA = {
    "model.safetensors": "60278d042c9990fda4fc7ac9eff0df24d69350841a97374b446554a3f57a76c0",
    "config.json": "d058381ecdf5388e7e3ab89b9c0c6e88b86d6d284987555762ae1ee353fffd5f",
    "tokenizer.json": "c9139ce8f5b68d839dfbb4cd64bf443d07c97ab2218f48720d0b2065b5c83179",
}


def stories(path):
    with path.open("rb") as file:
        prefix = file.read(1_616_583)
    if hashlib.sha256(prefix).hexdigest() != PREFIX_SHA:
        raise ValueError("Wrong TinyStories-valid.txt revision or line endings.")
    return [s.strip() for s in prefix.decode().split("<|endoftext|>")[1000:2000]]


def encode(image, texts):
    from tokenizers import Tokenizer, models, pre_tokenizers

    # Reconstruct the Unicode ByteLevel tokenizer from the firmware's merge table.
    alphabet = ["<|endoftext|>", *sorted(pre_tokenizers.ByteLevel.alphabet())]
    pairs = struct.unpack_from("<3582H", image, 4160 + 512)
    merges = []
    for a, b in zip(pairs[::2], pairs[1::2]):
        merges.append((alphabet[a], alphabet[b]))
        alphabet.append(alphabet[a] + alphabet[b])
    tok = Tokenizer(models.BPE({s: i for i, s in enumerate(alphabet)}, merges))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    return [[0, *enc.ids, 0] for enc in tok.encode_batch(texts)]


def summarize(texts, ids, losses):
    if len(losses) != len(texts) or not all(math.isfinite(v) and v > 0 for v in losses):
        raise ValueError("Missing or invalid story scores.")
    targets = sum(len(seq) - 1 for seq in ids)
    size = sum(len(t.encode()) for t in texts)
    return {
        "stories": len(texts),
        "targets": targets,
        "nats_per_token": sum(losses) / targets,
        "utf8_bytes": size,
        "bits_per_byte": sum(losses) / (size * math.log(2)),
    }


def score_bundle(texts, path, exe, disable_memory=False):
    image = path.read_bytes()
    meta = json.loads(Path(str(path) + ".json").read_bytes())
    if hashlib.sha256(image).hexdigest() != meta["sha256"]:
        raise ValueError("Model digest mismatch.")
    ids = encode(image, texts)
    if disable_memory:
        spec, count, dictionary = struct.unpack_from("<3I", image, 52)
        dense = struct.unpack_from("<I", image, spec + 12)[0]
        begin = spec + 16 + dense
        if count != 1 or dictionary - begin != 466944 * 14:
            raise ValueError("Unexpected memory layout.")
        image = image[:begin] + bytes(dictionary - begin) + image[dictionary:]
    data = str(len(ids)) + "\n" + "".join(f"{len(s)} " + " ".join(map(str, s)) + "\n" for s in ids)
    if hashlib.sha256(data.encode()).hexdigest() != TOKEN_SHA:
        raise ValueError("Tokenized corpus differs from the test split.")
    member, = meta["models"]
    name, weight_sha = member["name"], member["weight_sha256"]
    with tempfile.TemporaryDirectory() as directory:
        if disable_memory:
            path = Path(directory) / "disabled.q8"
            path.write_bytes(image)
            name = "without_memory"
            weight_sha = hashlib.sha256(image[spec + 16:dictionary]).hexdigest()
        raw = subprocess.check_output([exe.resolve(), path, "0", "score"], input=data.encode())
    scores = summarize(texts, ids, list(map(float, raw.split())))
    return {name: dict(weight_sha256=weight_sha, **scores)}


def score_lm(texts, ids, model, batch_size):
    import torch

    losses = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(ids), batch_size):
            batch = [torch.tensor(s, device=model.device) for s in ids[i : i + batch_size]]
            tokens = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=-100)
            if tokens.shape[1] - 1 > model.config.max_position_embeddings:
                raise ValueError("Story exceeds the checkpoint context.")
            logits = model(tokens[:, :-1].clamp_min(0), use_cache=False).logits
            ce = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), tokens[:, 1:].flatten(), reduction="none", ignore_index=-100
            )
            losses.extend(ce.view(len(batch), -1).double().sum(dim=1).tolist())
    return summarize(texts, ids, losses)


def score_base(texts, path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if hashlib.sha256((path / "pytorch_model.bin").read_bytes()).hexdigest() != BASE_SHA:
        raise ValueError("Expected the pinned TinyStories-33M checkpoint.")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    sequences = tok(texts, add_special_tokens=False)["input_ids"]
    ids = [[tok.bos_token_id, *s, tok.eos_token_id] for s in sequences]
    for t, s in zip(texts, ids, strict=True):
        if tok.decode(s[1:-1]) != t:
            raise ValueError("Reference tokenizer does not preserve input text.")
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=False, weights_only=True
    )
    model.to("cpu")
    scores = score_lm(texts, ids, model, batch_size=2)
    return {"TinyStories-33M": dict(weight_sha256=BASE_SHA, **scores)}


def score_raising(texts, path):
    import torch
    from tokenizers import Tokenizer
    from transformers import LlamaForCausalLM

    for filename, digest in RAISING_SHA.items():
        if hashlib.sha256((path / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected tinystories-30m-base file: {filename}")
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok.normalizer = None  # NFKC would replace one ellipsis with three periods.
    ids = [enc.ids for enc in tok.encode_batch(texts, add_special_tokens=True)]
    for text, seq in zip(texts, ids, strict=True):
        if seq[0] != 2 or seq[-1] != 3 or tok.decode(seq[1:-1], skip_special_tokens=False) != text:
            raise ValueError("Expected BOS, the original text and EOS.")
    model = LlamaForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, dtype=torch.float32
    ).to("cpu")
    scores = score_lm(texts, sorted(ids, key=len), model, batch_size=4)
    return {"raising30": dict(weight_sha256=RAISING_SHA["model.safetensors"], **scores)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", type=Path, help="Compiled reference.cpp executable")
    mode.add_argument("--base", type=Path, help="Local TinyStories-33M checkpoint directory")
    mode.add_argument("--raising", type=Path, help="Local Raising-an-llm/tinystories-30m-base directory")
    parser.add_argument("--model", type=Path, default=ROOT / "models/booltree30.q8")
    parser.add_argument("--disable-memory", action="store_true", help="Zero the four learned memory banks")
    args = parser.parse_args()
    if args.disable_memory and not args.reference:
        parser.error("--disable-memory requires --reference.")
    inputs = stories(args.validation)
    if args.base:
        report = score_base(inputs, args.base)
    elif args.raising:
        report = score_raising(inputs, args.raising)
    else:
        report = score_bundle(inputs, args.model, args.reference, args.disable_memory)
    print(json.dumps(report, indent=2))
