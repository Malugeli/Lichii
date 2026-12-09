#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which GraphicsPipelineCacheKey fields split the graphics records of a shader cache v2 log.

  pipeline_key_stats.py <lichii-cache.v2.bin> [--json] [--top N] [--greedy N]

Every graphics record ends with its whole key: unique_hashes (6 x u64) and FixedPipelineState.
Keys compare like GraphicsPipelineCacheKey::operator==: the hashes and state.Size() bytes, the
driver fields cleared as GraphicsRecordKey does. Bytes past Size() are ignored, and a field past
Size() counts as 0. For every field and group of fields it prints how many values it takes, how
many keys would remain with it held constant, and in how many shader tuples it varies.

The layout below is what g++ 13 and clang++ give for the real headers (offsetof/sizeof probe of
fixed_pipeline_state.h with logging, fmt and boost containers stubbed out).

Output holds hashes and pipeline state only, never shader code. The caches hold the game's
shaders: keep them private. Standard library only.
"""

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cache_records  # noqa: E402

HASHES_SIZE = 48
STATE_SIZE = 1008
KEY_SIZE = HASHES_SIZE + STATE_SIZE

# FixedPipelineState member: (offset, size)
MEMBERS = {
    "raw1": (0, 4),
    "raw2": (4, 4),
    "color_formats": (8, 8),
    "driver_id": (16, 4),
    "driver_version": (20, 4),
    "alpha_test_ref": (24, 4),
    "point_size": (28, 4),
    "viewport_swizzles": (32, 32),
    "attribute_types": (64, 8),
    "dynamic_state": (72, 8),
    "attachments": (80, 32),
    "attributes": (112, 128),
    "binding_divisors": (240, 128),
    "vertex_strides": (368, 64),
    "xfb_state": (432, 560),
    "depth_bounds_min": (992, 4),
    "depth_bounds_max": (996, 4),
    "line_stipple_factor": (1000, 4),
    "line_stipple_pattern": (1004, 4),
}
_end = 0
for _offset, _size in MEMBERS.values():
    assert _offset == _end
    _end += _size
assert _end == STATE_SIZE

RAW1 = [("extended_dynamic_state", 0, 1), ("extended_dynamic_state_2", 1, 1),
        ("extended_dynamic_state_2_logic_op", 2, 1), ("extended_dynamic_state_3_blend", 3, 1),
        ("extended_dynamic_state_3_enables", 4, 1), ("dynamic_vertex_input", 5, 1),
        ("xfb_enabled", 6, 1), ("ndc_minus_one_to_one", 7, 1), ("polygon_mode", 8, 2),
        ("tessellation_primitive", 10, 2), ("tessellation_spacing", 12, 2),
        ("tessellation_clockwise", 14, 1), ("patch_control_points_minus_one", 15, 5),
        ("color_write_enable_dynamic", 20, 1), ("attachment0_dual_source_blend", 21, 1),
        ("topology", 24, 4), ("msaa_mode", 28, 4)]
RAW2 = [("alpha_test_func", 1, 3), ("early_z", 4, 1), ("depth_enabled", 5, 1),
        ("depth_format", 6, 5), ("y_negate", 11, 1), ("provoking_vertex_last", 12, 1),
        ("conservative_raster_enable", 13, 1), ("smooth_lines", 14, 1),
        ("alpha_to_coverage_enabled", 15, 1), ("alpha_to_one_enabled", 16, 1),
        ("app_stage", 17, 3)]
DYNAMIC_RAW1 = [("cull_face", 0, 2), ("cull_enable", 2, 1), ("primitive_restart_enable", 3, 1),
                ("depth_bias_enable", 4, 1), ("rasterize_enable", 5, 1), ("logic_op", 6, 4),
                ("logic_op_enable", 10, 1), ("depth_clamp_disabled", 11, 1),
                ("line_stipple_enable", 12, 1)]
STENCIL_FACE = [("action_stencil_fail", 0, 3), ("action_depth_fail", 3, 3),
                ("action_depth_pass", 6, 3), ("test_func", 9, 3)]
DYNAMIC_RAW2 = ([(f"front.{name}", bit, width) for name, bit, width in STENCIL_FACE] +
                [(f"back.{name}", bit + 12, width) for name, bit, width in STENCIL_FACE] +
                [("stencil_enable", 24, 1), ("depth_write_enable", 25, 1),
                 ("depth_bounds_enable", 26, 1), ("depth_test_enable", 27, 1),
                 ("front_face", 28, 1), ("depth_test_func", 29, 3)])
ATTACHMENT = [("mask_r", 0, 1), ("mask_g", 1, 1), ("mask_b", 2, 1), ("mask_a", 3, 1),
              ("equation_rgb", 4, 3), ("equation_a", 7, 3), ("factor_source_rgb", 10, 5),
              ("factor_dest_rgb", 15, 5), ("factor_source_a", 20, 5), ("factor_dest_a", 25, 5),
              ("enable", 30, 1)]
VERTEX_ATTRIBUTE = [("enabled", 0, 1), ("buffer", 1, 5), ("offset", 6, 14), ("type", 20, 3),
                    ("size", 23, 6)]
NUM_RENDER_TARGETS = 8
NUM_VIEWPORTS = 16
NUM_VERTEX_ATTRIBUTES = 32
NUM_VERTEX_ARRAYS = 32
NUM_XFB_BUFFERS = 4
XFB_LAYOUT_SIZE = 12
XFB_VARYINGS_SIZE = 32 * 4

FEATURE_FLAGS = ["extended_dynamic_state", "extended_dynamic_state_2",
                 "extended_dynamic_state_2_logic_op", "extended_dynamic_state_3_blend",
                 "extended_dynamic_state_3_enables", "dynamic_vertex_input",
                 "color_write_enable_dynamic", "xfb_enabled"]


def _mask(byte_offset, bit, width):
    return ((1 << width) - 1) << ((HASHES_SIZE + byte_offset) * 8 + bit)


def _build_atoms():
    """Every field of the state as (name, group, mask), the unused bits of a word included."""
    atoms = []

    def word(prefix, group, offset, fields, unused):
        used = 0
        for name, bit, width in fields:
            atoms.append((prefix + name, group or name, _mask(offset, bit, width)))
            used |= _mask(offset, bit, width)
        atoms.append((prefix + unused, group or unused, _mask(offset, 0, 32) & ~used))

    def plain(name, group, offset, size):
        atoms.append((name, group, _mask(offset, 0, size * 8)))

    word("", None, MEMBERS["raw1"][0], RAW1, "raw1.unused_bits")
    word("", None, MEMBERS["raw2"][0], RAW2, "raw2.unused_bits")
    for i in range(NUM_RENDER_TARGETS):
        plain(f"color_formats[{i}]", "color_formats", MEMBERS["color_formats"][0] + i, 1)
    plain("driver_id", "driver", *MEMBERS["driver_id"])
    plain("driver_version", "driver", *MEMBERS["driver_version"])
    plain("alpha_test_ref", "alpha_test_ref", *MEMBERS["alpha_test_ref"])
    plain("point_size", "point_size", *MEMBERS["point_size"])
    for i in range(NUM_VIEWPORTS):
        plain(f"viewport_swizzles[{i}]", "viewport_swizzles",
              MEMBERS["viewport_swizzles"][0] + i * 2, 2)
    plain("attribute_types", "attribute_types", *MEMBERS["attribute_types"])
    offset = MEMBERS["dynamic_state"][0]
    word("dynamic_state.", "dynamic_state", offset, DYNAMIC_RAW1, "raw1_unused_bits")
    word("dynamic_state.", "dynamic_state", offset + 4, DYNAMIC_RAW2, "raw2_unused_bits")
    for i in range(NUM_RENDER_TARGETS):
        word(f"attachments[{i}].", "attachments", MEMBERS["attachments"][0] + i * 4,
             ATTACHMENT, "unused_bits")
    for i in range(NUM_VERTEX_ATTRIBUTES):
        word(f"attributes[{i}].", "attributes", MEMBERS["attributes"][0] + i * 4,
             VERTEX_ATTRIBUTE, "unused_bits")
    for i in range(NUM_VERTEX_ARRAYS):
        plain(f"binding_divisors[{i}]", "binding_divisors",
              MEMBERS["binding_divisors"][0] + i * 4, 4)
    for i in range(NUM_VERTEX_ARRAYS):
        plain(f"vertex_strides[{i}]", "vertex_strides", MEMBERS["vertex_strides"][0] + i * 2, 2)
    offset = MEMBERS["xfb_state"][0]
    for i in range(NUM_XFB_BUFFERS):
        plain(f"xfb_state.layouts[{i}]", "xfb_state", offset + i * XFB_LAYOUT_SIZE,
              XFB_LAYOUT_SIZE)
    offset += NUM_XFB_BUFFERS * XFB_LAYOUT_SIZE
    for i in range(NUM_XFB_BUFFERS):
        plain(f"xfb_state.varyings[{i}]", "xfb_state", offset + i * XFB_VARYINGS_SIZE,
              XFB_VARYINGS_SIZE)
    assert offset + NUM_XFB_BUFFERS * XFB_VARYINGS_SIZE == MEMBERS["depth_bounds_min"][0]
    plain("depth_bounds_min", "depth_bounds", *MEMBERS["depth_bounds_min"])
    plain("depth_bounds_max", "depth_bounds", *MEMBERS["depth_bounds_max"])
    plain("line_stipple_factor", "line_stipple", *MEMBERS["line_stipple_factor"])
    plain("line_stipple_pattern", "line_stipple", *MEMBERS["line_stipple_pattern"])
    return atoms


ATOMS = _build_atoms()
ATOM_MASKS = {name: mask for name, _, mask in ATOMS}
HASH_MASK = (1 << (HASHES_SIZE * 8)) - 1
FULL_MASK = (1 << (KEY_SIZE * 8)) - 1
DRIVER_MASK = ATOM_MASKS["driver_id"] | ATOM_MASKS["driver_version"]
_covered = 0
for _, _, _m in ATOMS:
    assert _covered & _m == 0
    _covered |= _m
assert _covered == FULL_MASK & ~HASH_MASK


def _groups():
    groups = {}
    for _, group, mask in ATOMS:
        groups[group] = groups.get(group, 0) | mask
    del groups["driver"]
    return groups


def _fields():
    """Every atom, and each array field across its elements and each element whole."""
    fields = {name: mask for name, group, mask in ATOMS if group != "driver"}
    for name, mask in list(fields.items()):
        if "[" in name:
            array, rest = name.split("[", 1)
            index, rest = rest.split("]", 1)
            if rest:
                across = f"{array}[*]{rest}"
                fields[across] = fields.get(across, 0) | mask
                element = f"{array}[{index}]"
                fields[element] = fields.get(element, 0) | mask
        elif name.startswith("dynamic_state.front.") or name.startswith("dynamic_state.back."):
            face = name.rsplit(".", 1)[0]
            fields[face] = fields.get(face, 0) | mask
    return fields


GROUPS = _groups()
FIELDS = _fields()


def field_value(key, name):
    mask = ATOM_MASKS[name]
    shift = (mask & -mask).bit_length() - 1
    return (key & mask) >> shift


def _raw1(key):
    return (key >> (HASHES_SIZE * 8)) & 0xFFFFFFFF


def _bit(raw1, name):
    for field, bit, width in RAW1:
        if field == name:
            return (raw1 >> bit) & ((1 << width) - 1)
    raise KeyError(name)


def state_size(raw1):
    """FixedPipelineState::Size()"""
    if _bit(raw1, "xfb_enabled"):
        return STATE_SIZE
    if _bit(raw1, "dynamic_vertex_input") and _bit(raw1, "extended_dynamic_state_3_blend"):
        return MEMBERS["attachments"][0]
    if _bit(raw1, "dynamic_vertex_input"):
        return MEMBERS["attributes"][0]
    if _bit(raw1, "extended_dynamic_state"):
        return MEMBERS["vertex_strides"][0]
    return MEMBERS["xfb_state"][0]


def canonical_key(key_bytes):
    """The key as an int (hashes in the low 384 bits), cut to Size() and driver cleared."""
    key = int.from_bytes(key_bytes[-KEY_SIZE:], "little")
    size = state_size(_raw1(key))
    return key & ((1 << ((HASHES_SIZE + size) * 8)) - 1) & ~DRIVER_MASK


def pack_key(hashes, **values):
    """A key from its hashes and field values by atom name (dots and brackets as in ATOMS)."""
    key = 0
    for index, value in enumerate(hashes):
        key |= value << (index * 64)
    for name, value in values.items():
        mask = ATOM_MASKS[name]
        shift = (mask & -mask).bit_length() - 1
        if value << shift & ~mask:
            raise ValueError(f"{name}: {value:#x} out of range")
        key |= value << shift
    return key.to_bytes(KEY_SIZE, "little")


def load_keys(path):
    with open(path, "rb") as file:
        data = file.read()
    keys, damaged = [], 0
    for kind, _, payload in cache_records.parse_log(memoryview(data)):
        if kind != cache_records.KIND_GRAPHICS:
            continue
        if len(payload) < KEY_SIZE + 4:
            damaged += 1
            continue
        keys.append(canonical_key(payload))
    return keys, damaged


def _remaining(keys, cleared):
    keep = FULL_MASK & ~cleared
    return len(set(map(keep.__and__, keys)))


def _percentile(sorted_values, fraction):
    if not sorted_values:
        return 0
    return sorted_values[min(len(sorted_values) - 1, int(fraction * len(sorted_values)))]


def _tuple_name(key):
    return ",".join(f"{i}:{(key >> (i * 64)) & (2**64 - 1):016x}" for i in range(6)
                    if (key >> (i * 64)) & (2**64 - 1))


def analyze(keys, top=20, greedy=10):
    records = len(keys)
    unique = list(set(keys))
    total = len(unique)
    tuples = Counter(map(HASH_MASK.__and__, unique))
    per_tuple = sorted(tuples.values())
    varying = 0
    if unique:
        first = unique[0]
        for key in unique:
            varying |= key ^ first

    def stats(mask):
        if not mask & varying:
            return {"distinct": 1, "remaining": total, "saved": 0}
        distinct = len(set(map(mask.__and__, unique)))
        remaining = _remaining(unique, mask)
        return {"distinct": distinct, "remaining": remaining, "saved": total - remaining}

    groups = []
    for name, mask in GROUPS.items():
        entry = {"group": name, **stats(mask), "varies_in_tuples": 0}
        if mask & varying:
            pairs = set(map((HASH_MASK | mask).__and__, unique))
            counts = Counter(map(HASH_MASK.__and__, pairs))
            entry["varies_in_tuples"] = sum(1 for count in counts.values() if count > 1)
        groups.append(entry)
    groups.sort(key=lambda entry: (-entry["saved"], -entry["distinct"], entry["group"]))

    fields = [{"field": name, **stats(mask)} for name, mask in FIELDS.items()
              if mask & varying]
    fields.sort(key=lambda entry: (-entry["saved"], -entry["distinct"], entry["field"]))

    cumulative = []
    cleared = 0
    candidates = [entry["group"] for entry in groups if entry["distinct"] > 1]
    for _ in range(min(greedy, len(candidates))):
        best = min(candidates, key=lambda name: (_remaining(unique, cleared | GROUPS[name]), name))
        cleared |= GROUPS[best]
        candidates.remove(best)
        cumulative.append({"group": best, "remaining": _remaining(unique, cleared)})

    features = {}
    for name in FEATURE_FLAGS:
        features[name] = sum(1 for key in unique if field_value(key, name))
    sizes = Counter(state_size(_raw1(key)) for key in unique)

    return {
        "graphics_records": records,
        "unique_keys": total,
        "shader_tuples": len(tuples),
        "keys_per_tuple": {"max": per_tuple[-1] if per_tuple else 0,
                           "p50": _percentile(per_tuple, 0.5),
                           "p90": _percentile(per_tuple, 0.9),
                           "p99": _percentile(per_tuple, 0.99)},
        "top_tuples": [{"shaders": _tuple_name(key), "keys": count}
                       for key, count in tuples.most_common(top)],
        "feature_flags": features,
        "state_sizes": {str(size): count for size, count in sorted(sizes.items())},
        "groups": groups,
        "greedy": cumulative,
        "fields": fields,
    }


def print_text(result, damaged, out):
    p = lambda *args: print(*args, file=out)  # noqa: E731
    p(f"graphics records {result['graphics_records']} (damaged {damaged}), "
      f"unique keys {result['unique_keys']}, shader tuples {result['shader_tuples']}")
    k = result["keys_per_tuple"]
    p(f"keys per tuple: max {k['max']} p50 {k['p50']} p90 {k['p90']} p99 {k['p99']}")
    p("feature flags (keys with flag set): " +
      ", ".join(f"{name} {count}" for name, count in result["feature_flags"].items()))
    p("state Size() bytes: " +
      ", ".join(f"{size}: {count}" for size, count in result["state_sizes"].items()))
    p("\ntop tuples:")
    for entry in result["top_tuples"]:
        p(f"  {entry['keys']:7d}  {entry['shaders']}")
    p("\ngroups held constant:         distinct  remaining     saved  varies_in_tuples")
    for e in result["groups"]:
        p(f"  {e['group']:34s} {e['distinct']:7d} {e['remaining']:9d} {e['saved']:9d} "
          f"{e['varies_in_tuples']:9d}")
    p("\ngreedy, cumulative:")
    for e in result["greedy"]:
        p(f"  + {e['group']:34s} {e['remaining']:9d}")
    p("\nvarying fields held constant: distinct  remaining     saved")
    for e in result["fields"]:
        p(f"  {e['field']:40s} {e['distinct']:7d} {e['remaining']:9d} {e['saved']:9d}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cache")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--top", type=int, default=20, help="largest shader tuples to list")
    parser.add_argument("--greedy", type=int, default=10, help="groups to clear one by one")
    args = parser.parse_args(argv)
    keys, damaged = load_keys(args.cache)
    result = analyze(keys, args.top, args.greedy)
    if args.json:
        json.dump(dict(result, damaged=damaged), sys.stdout, indent=1)
        print()
    else:
        print_text(result, damaged, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
