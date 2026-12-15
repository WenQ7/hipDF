# SPDX-License-Identifier: Apache-2.0
"""Check the PR selector and the runner's actual target list without a device."""

import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
selector = runpy.run_path(str(ROOT / "ci/hcu-plan.py"))
plan = selector["plan"]


def runner(suites, arch="gfx938"):
    env = dict(os.environ, TARGET_ARCH=arch, HIPDF_SUITES=" ".join(suites))
    with tempfile.TemporaryDirectory() as work:
        line = subprocess.check_output(
            ["bash", "ci/test-hcu.sh", work, "--plan-only"], cwd=ROOT, env=env, text=True
        )
    fields = dict(item.split(": ", 1) for item in line.strip().split(" | "))
    return fields["Build"].split(), fields["CTest"].split()


class SelectionTests(unittest.TestCase):
    def test_docs_and_manual(self):
        self.assertFalse(plan(["README.md", "docs/index.rst", "img/a.png", "LICENSE"])[0])
        self.assertEqual(plan([], both=True), (True, ["gfx938", "gfx936"], ["core"]))

    def test_operator_only(self):
        for path, target in {
            "groupby/hash/groupby.cu": "GROUPBY_TEST",
            "io/orc/dict_enc.cu": "ORC_TEST",
            "rolling/rolling.cu": "ROLLING_TEST",
            "quantiles/tdigest/tdigest.cu": "QUANTILES_TEST",
            "hash/xxhash_32.cu": "HASHING_TEST",
            "join/hash_join/hash_join.cu": "JOIN_TEST",
            "strings/combine/join.cu": "STRINGS_TEST",
            "stream_compaction/filter/filter.cu": "FILTER_TEST",
        }.items():
            with self.subTest(path=path):
                self.assertEqual(plan(["cpp/src/" + path]), (True, ["gfx938"], [target]))

    def test_registered_sources(self):
        owners = selector["test_owners"]()
        self.assertEqual(owners["cpp/tests/io/parquet_common.cpp"],
                         {"HYBRID_SCAN_TEST", "PARQUET_DELETION_VECTORS_TEST", "PARQUET_TEST"})
        self.assertEqual(plan(["cpp/tests/io/json/json_writer.cpp"])[2], ["JSON_WRITER_TEST"])
        registered = set.union(*owners.values())
        for module, names in selector["MODULES"].items():
            self.assertFalse(set(names.split()) - registered - {"core"}, module)
        build, tests = runner(["core"])
        self.assertEqual(len(tests), 11)
        self.assertIn("FILTER_DIRECT_TEST", tests)
        self.assertNotIn("FILTER_DIRECT_TEST", build)
        self.assertTrue(set(tests) - {"FILTER_DIRECT_TEST"} <= registered)

    def test_broad_and_unknown(self):
        for path in ["cpp/build-hcu.sh", "cpp/include/cudf/types.hpp", "cpp/CMakeLists.txt",
                     "cpp/scripts/dtk-hcu/dependencies.txt", "ci/hcu-plan.py"]:
            self.assertEqual(plan([path]), (True, ["gfx938", "gfx936"], ["core"]))
        self.assertIn("ORC_TEST", plan(["cpp/include/cudf/io/orc.hpp"])[2])
        self.assertEqual(plan(["cpp/src/new_module/a.cpp"])[2], ["core"])
        self.assertEqual(plan(["cpp/src/rolling/a.cu"], both=True)[2], ["ROLLING_TEST"])

    def test_union_and_deduplication(self):
        paths = ["cpp/src/groupby/hash/a.cu", "cpp/tests/groupby/sum_tests.cpp",
                 "docs/readme.md", "cpp/src/io/orc/writer.cu"]
        suites = plan(paths)[2]
        self.assertEqual(suites, ["GROUPBY_TEST", "ORC_TEST"])
        build, tests = runner(suites)
        self.assertEqual(tests, suites)
        self.assertNotIn("JOIN_TEST", build)
        self.assertNotIn("PARQUET_TEST", build)
        build, tests = runner(["core", "GROUPBY_TEST", "JOIN_TEST"])
        self.assertEqual(len(build), len(set(build)))
        self.assertIn("JOIN_TEST", tests)
        self.assertNotIn("PARQUET_TEST", tests)

    def test_streams_and_filter(self):
        suites = plan(["cpp/tests/streams/groupby_test.cpp"])[2]
        self.assertIn("cudf_identify_stream_usage_mode_testing", runner(suites)[0])
        suites = ["STREAM_COMPACTION_TEST"]
        self.assertEqual(runner(suites, "gfx936")[1], suites)
        self.assertEqual(runner(suites)[1], suites + ["FILTER_DIRECT_TEST"])

    def test_renames_and_architecture_guards(self):
        # Exercise the same two-commit diff as the workflow, not just plan().
        with tempfile.TemporaryDirectory() as work:
            def git(*args):
                subprocess.run(["git", *args], cwd=work, check=True)

            def selection():
                return subprocess.check_output(
                    [sys.executable, str(ROOT / "ci/hcu-plan.py")], cwd=work, text=True
                ).splitlines()

            git("init", "-q")
            git("config", "user.name", "CI")
            git("config", "user.email", "ci@example.invalid")
            old = Path(work) / "cpp/src/groupby/a.cu"
            new = Path(work) / "cpp/src/io/orc/b.cu"
            old.parent.mkdir(parents=True)
            new.parent.mkdir(parents=True)
            old.write_text("// test")
            git("add", ".")
            git("commit", "-qm", "base")
            old.rename(new)
            git("add", "-A")
            git("commit", "-qm", "rename")
            self.assertIn("suites=GROUPBY_TEST ORC_TEST", selection())
            new.write_text("#ifdef __gfx936__\n#endif\n")
            git("commit", "-qam", "guard")
            self.assertIn('targets=["gfx938", "gfx936"]', selection())
            self.assertIn("suites=ORC_TEST", selection())

    def test_python_and_benchmarks(self):
        suites = plan(["python/dask_cudf/dask_cudf/io/parquet.py"])[2]
        self.assertEqual(suites, ["dask_cudf", "python"])
        self.assertEqual(runner(suites), (["cudf"], ["none"]))
        suites = plan(["cpp/benchmarks/io/parquet.cpp"])[2]
        self.assertEqual(runner(suites), (["cudf", "benchmarks/all"], ["none"]))
        self.assertEqual(plan(["python/cudf_polars/a.py", "cpp/src/rolling/a.cu"])[2],
                         ["ROLLING_TEST", "cudf_polars", "python"])


if __name__ == "__main__":
    unittest.main()
