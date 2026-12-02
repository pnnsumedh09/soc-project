"""Combine existing Q4_0 rows in the course LFM2-350M GGUF. Python stdlib only."""
import argparse
import hashlib
import io
import struct
from math import prod
from pathlib import Path


def u32(stream):
    return struct.unpack("<I", stream.read(4))[0]


def u64(stream):
    return struct.unpack("<Q", stream.read(8))[0]


def string(stream):
    return stream.read(u64(stream)).decode()


def skip(stream, kind, count=1):
    widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if kind in widths:
        stream.seek(count * widths[kind], 1)
    else:
        for _ in range(count):
            if kind == 8:
                stream.seek(u64(stream), 1)
            elif kind == 9:
                skip(stream, u32(stream), u64(stream))
            else:
                raise ValueError("unknown metadata type")


def align(n):
    return (n + 31) // 32 * 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pack", choices=["qkv", "ffn", "both"], default="both")
    args = parser.parse_args()
    data = args.source.read_bytes()
    # Pins metadata, alignment, row formats, layer ordering and the absence of
    # adapters/side tensors. Never silently rewrite a different GGUF variant.
    if hashlib.sha256(data).hexdigest() != "8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796":
        parser.error("expected the course LFM2-350M-Q4_0.gguf (SHA256 8e3ebc1c...)")
    stream = io.BytesIO(data)
    stream.seek(8)
    nt, nk = u64(stream), u64(stream)
    for _ in range(nk):
        string(stream)
        skip(stream, u32(stream))
    end_metadata = stream.tell()
    descriptors = []
    for _ in range(nt):
        name = string(stream)
        shape = tuple(u64(stream) for _ in range(u32(stream)))
        descriptors.append((name, shape, u32(stream), u64(stream)))
    base = align(stream.tell())
    tensors = {}
    for name, shape, kind, offset in descriptors:
        # (elements per block, bytes per block) for F32, Q4_0 and Q6_K.
        block, size = {0: (1, 4), 2: (32, 18), 14: (256, 210)}[kind]
        length = prod(shape) // block * size
        tensors[name] = (shape, kind, [memoryview(data)[base + offset:base + offset + length]])

    def combine(prefix, parts, target):
        rows = [tensors.pop(prefix + part + ".weight") for part in parts]
        width = rows[0][0][0]
        assert all(kind == 2 and shape[0] == width for shape, kind, _ in rows)
        tensors[prefix + target + ".weight"] = (
            (width, sum(shape[1] for shape, _, _ in rows)), 2,
            [blob for _, _, blobs in rows for blob in blobs])

    for layer in range(16):
        prefix = "blk.%d." % layer
        if args.pack in ("both", "qkv") and prefix + "attn_q.weight" in tensors:
            combine(prefix, ["attn_q", "attn_k", "attn_v"], "attn_qkv")
        if args.pack in ("both", "ffn"):
            combine(prefix, ["ffn_gate", "ffn_up"], "ffn_gate_up")

    with args.output.open("xb") as out:
        out.write(data[:8] + struct.pack("<Q", len(tensors)) + data[16:end_metadata])
        offset = 0
        for name, (shape, kind, blobs) in tensors.items():
            raw = name.encode()
            out.write(struct.pack("<Q", len(raw)) + raw + struct.pack("<I", len(shape)))
            out.write(struct.pack("<" + "Q" * len(shape) + "IQ", *shape, kind, offset))
            offset += align(sum(map(len, blobs)))
        for _, _, blobs in tensors.values():
            out.write(bytes(align(out.tell()) - out.tell()))
            for blob in blobs:
                out.write(blob)
        out.write(bytes(align(out.tell()) - out.tell()))
    print(f"{args.pack}: {nt} -> {len(tensors)} tensors; original weight bytes retained")


if __name__ == "__main__":
    main()
