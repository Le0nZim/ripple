"""Writes the files that RIPPLE's GEFF, Zarr, Blosc and Zstandard tests read.

The tests check RIPPLE's own readers (Java) against files written by the
reference Python libraries. Run this to make the files again:

    pip install geff zarr numcodecs zstandard networkx numpy tracksdata
    python make_fixtures.py OUTPUT_FOLDER

It writes geff.zip (GEFF folders and expected.json), zstd.zip and blosc.zip
(compressed data with the length and SHA-256 of what it decompresses to).
"""
import hashlib
import json
import os
import random
import shutil
import sys
import zipfile

import geff
import networkx as nx
import numcodecs
import numpy as np
import zarr
import zarr.codecs as zc
import zstandard

out = os.path.abspath(sys.argv[1])
work = os.path.join(out, "work")
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
rng = np.random.default_rng(7)
random.seed(7)


def lineage(n_roots, frames, step=1.0, start_id=1):
    """Tracks that move, divide once in a while, and skip a frame once in a while."""
    nodes, edges, next_id = [], [], start_id
    live = []
    for r in range(n_roots):
        nodes.append([next_id, 0, 10.0 + 7 * r, 12.0 + 5 * r])
        live.append(next_id)
        next_id += 1
    pos = {n[0]: (n[2], n[3]) for n in nodes}
    for f in range(1, frames):
        new_live = []
        for parent in live:
            py, px = pos[parent]
            kids = 2 if random.random() < 0.06 and len(live) + len(new_live) < 14 else 1
            if random.random() < 0.05:
                new_live.append(parent)  # no detection on this frame: the next link spans two frames
                continue
            for k in range(kids):
                y = py + round(random.uniform(-2, 2) * 4) / 4 + 3 * k
                x = px + round(random.uniform(-2, 2) * 4) / 4
                nodes.append([next_id, f, y, x])
                pos[next_id] = (y, x)
                edges.append([parent, next_id])
                new_live.append(next_id)
                next_id += 1
        live = new_live
    return nodes, edges


expected = {}


def remember(name, nodes, edges, **more):
    """What RIPPLE has to read from a GEFF: the detections as [id, time, y, x] and the links."""
    expected[name] = dict(nodes=[[int(n[0]), float(n[1]), float(n[2]), float(n[3])] for n in nodes],
                          edges=[[int(a), int(b)] for a, b in edges], **more)


def graph_of(nodes, edges, extra=None):
    g = nx.DiGraph()
    for i, (nid, t, y, x) in enumerate(nodes):
        g.add_node(int(nid), t=int(t), y=float(y), x=float(x), **(extra(i) if extra else {}))
    g.add_edges_from((int(a), int(b)) for a, b in edges)
    return g


# 1 and 2: the reference writer, in both Zarr versions.
nodes, edges = lineage(4, 30)
for fmt in (3, 2):
    name = f"reference_v{fmt}.geff"
    geff.write(graph_of(nodes, edges, lambda i: dict(track_id=1 + i % 5)), os.path.join(work, name),
               axis_names=["t", "y", "x"], axis_units=["frame", "pixel", "pixel"],
               axis_types=["time", "space", "space"], zarr_format=fmt)
    remember(name, nodes, edges)

# 3: times in seconds and positions in micrometers.
nodes_s = [[n[0], n[1] * 2.5, n[2] * 0.5, n[3] * 0.5] for n in nodes]
g = nx.DiGraph()
for nid, t, y, x in nodes_s:
    g.add_node(int(nid), time=float(t), pos_y=float(y), pos_x=float(x))
g.add_edges_from((int(a), int(b)) for a, b in edges)
geff.write(g, os.path.join(work, "seconds_micrometers.geff"), axis_names=["time", "pos_y", "pos_x"],
           axis_units=["second", "micrometer", "micrometer"], axis_types=["time", "space", "space"])
remember("seconds_micrometers.geff", nodes_s, edges, space_unit="micrometer", frame_step=2.5)

# 4: what tracksdata writes (HOCT, Ultrack): axes without units, a depth axis, tracklet IDs, and the
# detections and links the solver did not choose beside the chosen ones.
nodes3, edges3 = lineage(3, 20, start_id=100)
chosen_node = [random.random() > 0.15 for _ in nodes3]
kept = {n[0] for n, c in zip(nodes3, chosen_node) if c}
g = nx.DiGraph()
for (nid, t, y, x), c in zip(nodes3, chosen_node):
    g.add_node(int(nid), t=int(t), z=float(nid % 4), y=float(y), x=float(x), tracklet_id=int(nid // 7 + 1),
               solution=bool(c), bbox=np.array([0, 0, 0, 2, 2, 2], dtype=np.int64))
edges3_all = []
for a, b in edges3:
    ok = a in kept and b in kept
    g.add_edge(int(a), int(b), solution=bool(ok))
    edges3_all.append((a, b, ok))
extra_edges = [(nodes3[i][0], nodes3[i + 5][0]) for i in range(0, len(nodes3) - 5, 9)
               if nodes3[i][1] < nodes3[i + 5][1] and not g.has_edge(nodes3[i][0], nodes3[i + 5][0])]
for a, b in extra_edges:
    g.add_edge(int(a), int(b), solution=False)
path = os.path.join(work, "tracksdata_like.geff")
geff.write(g, path, axis_names=["t", "z", "y", "x"], axis_types=["time", "space", "space", "space"])
meta_file = os.path.join(path, "zarr.json")
meta = json.load(open(meta_file))
meta["attributes"]["geff"]["track_node_props"] = {"tracklet": "tracklet_id"}
json.dump(meta, open(meta_file, "w"), indent=2)
geff.validate_structure(path)
remember("tracksdata_like.geff", [n for n in nodes3 if n[0] in kept], [(a, b) for a, b, ok in edges3_all if ok],
         left_out_nodes=len(nodes3) - len(kept),
         left_out_edges=sum(1 for *_, ok in edges3_all if not ok) + len(extra_edges), depth=True,
         labels={str(int(n[0])): int(n[0] // 7 + 1) for n in nodes3 if n[0] in kept})

# 4b: a solved graph written by tracksdata itself, the way HOCT writes its result
# (assign_tracklet_ids, then to_geff). Left out when tracksdata is not installed.
try:
    import polars as pl
    from tracksdata.graph import RustWorkXGraph
except ImportError:
    print("NOT WRITTEN tracksdata.geff: tracksdata is not installed")
else:
    td = RustWorkXGraph()
    for key in ("y", "x"):
        td.add_node_attr_key(key, pl.Float64, 0.0)
    nodes4, edges4 = lineage(4, 25, start_id=1)
    new_id = {}
    for nid, t, y, x in nodes4:
        new_id[nid] = td.add_node({"t": int(t), "y": float(y), "x": float(x)})
    for a, b in edges4:
        td.add_edge(new_id[a], new_id[b], {})
    td.assign_tracklet_ids()
    td.to_geff(os.path.join(work, "tracksdata.geff"))
    tracklets = dict(zip(td.node_attrs()["node_id"].to_list(), td.node_attrs()["tracklet_id"].to_list()))
    remember("tracksdata.geff", [[new_id[n[0]], n[1], n[2], n[3]] for n in nodes4],
             [(new_id[a], new_id[b]) for a, b in edges4],
             labels={str(int(k)): int(v) for k, v in tracklets.items()})

# 5: the same graph stored in the other ways Zarr allows.
nodes5, edges5 = lineage(5, 45)
ids = np.array([n[0] for n in nodes5])
t = np.array([n[1] for n in nodes5])
y = np.array([n[2] for n in nodes5])
x = np.array([n[3] for n in nodes5])
e = np.array(edges5)
GEFF_META = {"geff_version": "1.3", "directed": True,
             "axes": [{"name": "t", "type": "time"}, {"name": "y", "type": "space"}, {"name": "x", "type": "space"}],
             "node_props_metadata": {k: {"identifier": k, "dtype": d, "varlength": False}
                                     for k, d in (("t", "int64"), ("y", "float64"), ("x", "float64"))},
             "edge_props_metadata": {}}


def manual(name, fmt, kw, types=("<u8", "<i8", "<f8", "<f8", "<u8"), kw2d=None):
    path = os.path.join(work, name)
    root = zarr.open_group(path, mode="w", zarr_format=fmt)
    root.attrs["geff"] = GEFF_META
    for key, a, dt in (("nodes/ids", ids, types[0]), ("nodes/props/t/values", t, types[1]),
                       ("nodes/props/y/values", y, types[2]), ("nodes/props/x/values", x, types[3]),
                       ("edges/ids", e, types[4])):
        a = a.astype(dt)
        k = dict(kw if a.ndim == 1 else (kw2d if kw2d is not None else kw))
        chunks = k.pop("chunks", 100)
        shards = k.pop("shards", None)
        if a.ndim == 2:
            chunks = (chunks, 2) if not isinstance(chunks, tuple) else chunks
            shards = (shards, 2) if shards and not isinstance(shards, tuple) else shards
        else:
            chunks = (chunks,)
            shards = (shards,) if shards else None
        arr = root.create_array(key, shape=a.shape, dtype=a.dtype, chunks=chunks, shards=shards, **k)
        arr[...] = a
    expected[name] = {"same": "stored_in_other_ways"}


remember("stored_in_other_ways", nodes5, edges5)
variants = [
    ("v2_zstd.geff", 2, dict(compressors=numcodecs.Zstd(level=5)), {}),
    ("v2_zlib_bigendian.geff", 2, dict(compressors=numcodecs.Zlib(level=6)),
     dict(types=(">u8", ">i4", ">f4", ">f8", ">u4"))),
    ("v2_gzip_slash.geff", 2, dict(compressors=numcodecs.GZip(level=5),
                                   chunk_key_encoding={"name": "v2", "separator": "/"}), {}),
    ("v2_lz4_small_types.geff", 2, dict(compressors=numcodecs.LZ4()), dict(types=("<u2", "<u1", "<f4", "<f4", "<u2"))),
    ("v2_raw_fortran.geff", 2, dict(compressors=None, order="F"), {}),
    ("v2_blosc_zstd_bitshuffle.geff", 2, dict(compressors=numcodecs.Blosc(cname="zstd", clevel=3, shuffle=2)), {}),
    ("v2_blosc_blosclz.geff", 2, dict(compressors=numcodecs.Blosc(cname="blosclz", clevel=9, shuffle=1), chunks=400),
     {}),
    ("v3_zstd_checksum.geff", 3, dict(compressors=zc.ZstdCodec(level=3, checksum=True)), {}),
    ("v3_gzip_bigendian.geff", 3, dict(compressors=zc.GzipCodec(level=5), serializer=zc.BytesCodec(endian="big")),
     dict(types=("uint32", "int16", "float32", "float64", "int64"))),
    ("v3_blosc_crc.geff", 3, dict(compressors=(zc.BloscCodec(cname="lz4", shuffle=zc.BloscShuffle.shuffle),
                                               zc.Crc32cCodec())), {}),
    ("v3_raw.geff", 3, dict(compressors=None), {}),
    ("v3_shards.geff", 3, dict(chunks=50, shards=200, compressors=zc.ZstdCodec(level=1)), {}),
    ("v3_shards_index_first.geff", 3,
     dict(chunks=200, serializer=zc.ShardingCodec(chunk_shape=(50,), codecs=[zc.BytesCodec(), zc.GzipCodec()],
                                                  index_location="start"), compressors=None),
     dict(kw2d=dict(chunks=200, serializer=zc.ShardingCodec(chunk_shape=(50, 1), codecs=[zc.BytesCodec()],
                                                            index_location="start"), compressors=None))),
    ("v3_transposed_links.geff", 3, dict(compressors=zc.ZstdCodec()),
     dict(kw2d=dict(compressors=zc.ZstdCodec(), filters=(zc.TransposeCodec(order=(1, 0)),)))),
    ("v3_dot_keys.geff", 3, dict(compressors=zc.ZstdCodec(), chunk_key_encoding={"name": "v2", "separator": "."}), {}),
]
for name, fmt, kw, more in variants:
    try:
        manual(name, fmt, kw, **more)
    except Exception as ex:  # a variant this version of zarr cannot write is left out
        shutil.rmtree(os.path.join(work, name), ignore_errors=True)
        print("NOT WRITTEN", name, type(ex).__name__, str(ex)[:160])

json.dump(expected, open(os.path.join(work, "expected.json"), "w"))


def zip_folder(target, folder):
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for base, dirs, files in sorted(os.walk(folder)):
            dirs.sort()
            for f in sorted(files):
                full = os.path.join(base, f)
                z.write(full, os.path.relpath(full, folder).replace(os.sep, "/"))


zip_folder(os.path.join(out, "geff.zip"), work)
print("geff.zip", len(expected), "GEFFs", os.path.getsize(os.path.join(out, "geff.zip")), "bytes")


def text(n):
    words = [b"track", b"frame", b"cell", b"division", b"x", b"y", b"neuron ", b"\n", b"0.125", b"mother"]
    b = bytearray()
    while len(b) < n:
        b += random.choice(words) + b" "
    return bytes(b[:n])


def vectors(target, items):
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as z:
        lines = []
        for name, comp, plain in items:
            z.writestr(name, comp)
            lines.append(f"{name} {len(plain)} {hashlib.sha256(plain).hexdigest()}")
        z.writestr("manifest.txt", "\n".join(lines) + "\n")
    print(os.path.basename(target), len(items), "files", os.path.getsize(target), "bytes")


payloads = {
    "empty": b"", "one": b"a",
    "zeros": bytes(300000),
    "random": rng.integers(0, 256, 3000, dtype=np.uint8).tobytes(),
    "text_small": text(100), "text": text(16000), "text_two_blocks": (text(2500) * 60)[:131073 + 5000],
    "ramp": np.arange(4000, dtype="<i8").tobytes(),
    "ids": np.sort(rng.integers(0, 10 ** 6, 1500)).astype("<u8").tobytes(),
    "quarter_steps": (np.cumsum(rng.integers(-8, 9, 2500)) / 4).astype("<f8").tobytes(),
    "frames": np.repeat(np.arange(400, dtype="<u2"), 150).tobytes(),
    "flags": (rng.random(30000) < 0.02).astype("u1").tobytes(),
    "four_values": rng.integers(0, 4, 9000, dtype=np.uint8).tobytes(),
}
items = []
for name, data in payloads.items():
    for level in (-3, 1, 3, 19):
        c = zstandard.ZstdCompressor(level=level, write_checksum=(level == 3), write_content_size=(level != 1))
        items.append((f"{name}_L{level}.zst", c.compress(data), data))
c = zstandard.ZstdCompressor(level=3)
co = c.compressobj()
data = payloads["text"] + payloads["zeros"] + payloads["ramp"]
items.append(("stream.zst", co.compress(data[:70000]) + co.flush(zstandard.COMPRESSOBJ_FLUSH_BLOCK)
              + co.compress(data[70000:]) + co.flush(), data))
items.append(("two_frames.zst", c.compress(payloads["text_small"]) + b"\x50\x2a\x4d\x18" + (5).to_bytes(4, "little")
              + b"hello" + c.compress(payloads["ramp"]), payloads["text_small"] + payloads["ramp"]))
vectors(os.path.join(out, "zstd.zip"), items)

items = []
arrays = {
    "ids_u8": np.sort(rng.integers(0, 10 ** 6, 700)).astype("<u8"),
    "frames_i4": np.repeat(np.arange(100, dtype="<i4"), 20),
    "pos_f8": (np.cumsum(rng.integers(-8, 9, 600)) / 4).astype("<f8"),
    "pos_f4": (np.cumsum(rng.integers(-8, 9, 1501)) / 4).astype("<f4"),
    "flags_u1": (rng.random(3000) < 0.05).astype("u1"),
    "u2_odd": np.arange(1003, dtype="<u2"),
    "tiny_i8": np.arange(9, dtype="<i8"),
    "random_u8": rng.integers(0, 2 ** 62, 150).astype("<u8"),
    "empty_f8": np.zeros(0, dtype="<f8"),
}
for name, a in arrays.items():
    for cname in ("lz4", "lz4hc", "zstd", "zlib", "blosclz"):
        for shuffle in (0, 1, 2):
            for blocksize in (0, 1024):
                codec = numcodecs.Blosc(cname=cname, clevel=5, shuffle=shuffle, blocksize=blocksize)
                items.append((f"{name}_{cname}_s{shuffle}_b{blocksize}.blosc", bytes(codec.encode(a)), a.tobytes()))
vectors(os.path.join(out, "blosc.zip"), items)
shutil.rmtree(work)
