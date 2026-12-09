#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later

import io
import json
import os
import struct
import sys
import tempfile
import unittest
import zlib
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cache_records  # noqa: E402
import pipeline_key_stats as stats  # noqa: E402

VERTEX = 0x1111222233334444
FRAGMENT = 0x5555666677778888
OTHER_FRAGMENT = 0x9999AAAABBBBCCCC
EDS = {"extended_dynamic_state": 1, "extended_dynamic_state_2": 1}


def record(kind, key, payload):
    header = struct.pack("<IHHIQ", cache_records.RECORD_MAGIC, kind, 0, len(payload), key)
    out = header + struct.pack("<I", zlib.crc32(header)) + payload + bytes(8)
    return out + bytes(-len(out) % 8)


def log(*records):
    header = cache_records.FILE_MAGIC + struct.pack("<IIQ", 2, 32, 0)
    return header + struct.pack("<II", zlib.crc32(header), 0) + b"".join(records)


def graphics(fragment=FRAGMENT, **values):
    # Environments are not read: only the key at the end of the payload
    return struct.pack("<I", 2) + bytes(64) + stats.pack_key([0, VERTEX, 0, 0, 0, fragment],
                                                             **values)


class LayoutTest(unittest.TestCase):
    def test_offsets(self):
        self.assertEqual(stats.KEY_SIZE, 1056)
        self.assertEqual(stats.MEMBERS["attachments"], (80, 32))
        self.assertEqual(stats.MEMBERS["xfb_state"], (432, 560))
        key = stats.pack_key([0] * 6, topology=0xE, **{"attributes[1].offset": 0x3FFF})
        state = key[48:]
        self.assertEqual(struct.unpack_from("<I", state, 0)[0], 0xE << 24)
        self.assertEqual(struct.unpack_from("<I", state, 116)[0], 0x3FFF << 6)

    def test_size_follows_fixed_pipeline_state(self):
        self.assertEqual(stats.state_size(0), 432)
        self.assertEqual(stats.state_size(1), 368)
        self.assertEqual(stats.state_size(1 << 5), 112)
        self.assertEqual(stats.state_size((1 << 5) | (1 << 3)), 80)
        self.assertEqual(stats.state_size(1 << 6), 1008)

    def test_bytes_past_size_and_driver_are_ignored(self):
        a = stats.pack_key([1] * 6, **EDS, **{"vertex_strides[0]": 16, "driver_id": 3})
        b = stats.pack_key([1] * 6, **EDS, **{"vertex_strides[0]": 32, "driver_id": 4})
        self.assertEqual(stats.canonical_key(a), stats.canonical_key(b))
        c = stats.pack_key([1] * 6, **{"vertex_strides[0]": 16})
        d = stats.pack_key([1] * 6, **{"vertex_strides[0]": 32})
        self.assertNotEqual(stats.canonical_key(c), stats.canonical_key(d))


class StatsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        records = []
        index = 0
        for fragment in (FRAGMENT, OTHER_FRAGMENT):
            for ref in range(10):
                for cull in range(2):
                    index += 1
                    records.append(record(2, index, graphics(
                        fragment, **EDS, alpha_test_ref=ref,
                        **{"dynamic_state.cull_face": cull,
                           "vertex_strides[0]": index})))
        index += 1
        records.append(record(2, index, graphics(FRAGMENT, **EDS, topology=4,
                                                  **{"attachments[0].enable": 1})))
        records.append(record(3, 99, struct.pack("<I", 1) + bytes(40)))
        self.path = os.path.join(self.dir.name, "lichii-cache.v2.bin")
        with open(self.path, "wb") as file:
            file.write(log(*records))

    def tearDown(self):
        self.dir.cleanup()

    def run_json(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(stats.main([self.path, "--json", *args]), 0)
        return json.loads(out.getvalue())

    def test_counts(self):
        result = self.run_json()
        self.assertEqual(result["graphics_records"], 41)
        self.assertEqual(result["unique_keys"], 41)
        self.assertEqual(result["shader_tuples"], 2)
        self.assertEqual(result["keys_per_tuple"]["max"], 21)
        self.assertEqual(result["top_tuples"][0],
                         {"shaders": f"1:{VERTEX:016x},5:{FRAGMENT:016x}", "keys": 21})
        self.assertEqual(result["feature_flags"]["extended_dynamic_state"], 41)
        self.assertEqual(result["feature_flags"]["dynamic_vertex_input"], 0)
        self.assertEqual(result["state_sizes"], {"368": 41})

    def test_groups(self):
        groups = {entry["group"]: entry for entry in self.run_json()["groups"]}
        self.assertEqual(groups["alpha_test_ref"],
                         {"group": "alpha_test_ref", "distinct": 10, "remaining": 5, "saved": 36,
                          "varies_in_tuples": 2})
        self.assertEqual(groups["dynamic_state"]["remaining"], 21)
        self.assertEqual(groups["vertex_strides"]["distinct"], 1)
        self.assertEqual(groups["topology"]["varies_in_tuples"], 1)
        self.assertEqual(groups["attachments"]["saved"], 0)

    def test_greedy_and_fields(self):
        result = self.run_json("--greedy", "3")
        self.assertEqual([entry["group"] for entry in result["greedy"]][:2],
                         ["alpha_test_ref", "dynamic_state"])
        self.assertEqual(result["greedy"][1]["remaining"], 3)
        fields = {entry["field"]: entry for entry in result["fields"]}
        self.assertEqual(fields["dynamic_state.cull_face"]["distinct"], 2)
        self.assertEqual(fields["attachments[*].enable"]["distinct"], 2)
        self.assertNotIn("vertex_strides[0]", fields)

    def test_text(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(stats.main([self.path]), 0)
        self.assertIn("unique keys 41, shader tuples 2", out.getvalue())


if __name__ == "__main__":
    unittest.main()
