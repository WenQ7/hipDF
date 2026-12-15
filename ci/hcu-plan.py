# SPDX-License-Identifier: Apache-2.0
"""Select HCU suites from the PR merge diff, including both sides of renames."""

import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

CPP = Path(__file__).resolve().parents[1] / "cpp"

# Prefer the most specific source directory. Multiple targets may cover one API.
MODULES = {
    "aggregation": "GROUPBY_TEST REDUCTIONS_TEST ROLLING_TEST",
    "ast": "AST_TEST",
    "binaryop": "BINARYOP_TEST",
    "bitmask": "BITMASK_TEST",
    "column": "COLUMN_TEST FACTORIES_TEST",
    "copying": "COPYING_TEST",
    "datetime": "DATETIME_OPS_TEST TIMEZONE_TEST",
    "dictionary": "DICTIONARY_TEST",
    "fixed_point": "FIXED_POINT_TEST",
    "filling": "FILLING_TEST",
    "groupby": "GROUPBY_TEST",
    "hash": "HASHING_TEST",
    "interop": "INTEROP_TEST",
    "io": "core ORC_TEST PARQUET_TEST",
    "io/comp": "COMPRESSION_TEST",
    "io/csv": "CSV_TEST",
    "io/fst": "FST_TEST LOGICAL_STACK_TEST",
    "io/json": "JSON_TEST JSON_WRITER_TEST NESTED_JSON_TEST JSON_TREE_CSR_TEST "
               "JSON_QUOTE_NORMALIZATION_TEST JSON_WHITESPACE_NORMALIZATION_TEST",
    "io/orc": "ORC_TEST",
    "io/parquet": "PARQUET_TEST HYBRID_SCAN_TEST PARQUET_DELETION_VECTORS_TEST",
    "io/statistics": "ORC_TEST PARQUET_TEST",
    "io/text": "MULTIBYTE_SPLIT_TEST DATA_CHUNK_SOURCE_TEST",
    "io/utilities/row_selection.cpp": "ROW_SELECTION_TEST",
    "io/utilities/type_inference.cu": "TYPE_INFERENCE_TEST",
    "io/utilities": "ROW_SELECTION_TEST TYPE_INFERENCE_TEST CSV_TEST JSON_TEST ORC_TEST PARQUET_TEST",
    "jit": "JIT_PARSER_TEST ROW_IR_TEST TRANSFORM_TEST",
    "join": "JOIN_TEST",
    "json": "JSON_PATH_TEST",
    "labeling": "LABEL_BINS_TEST",
    "lists": "LISTS_TEST",
    "merge": "MERGE_TEST",
    "partitioning": "PARTITIONING_TEST",
    "quantiles": "QUANTILES_TEST",
    "reductions": "REDUCTIONS_TEST",
    "replace": "REPLACE_TEST REPLACE_NULLS_TEST REPLACE_NANS_TEST NORMALIZE_REPLACE_TEST CLAMP_TEST",
    "reshape": "RESHAPE_TEST",
    "rolling": "ROLLING_TEST",
    "round": "ROUND_TEST",
    "row_operator": "ROW_OPERATOR_TEST GROUPBY_TEST JOIN_TEST SORT_TEST",
    "runtime": "ROW_IR_TEST AST_TEST TRANSFORM_TEST",
    "scalar": "SCALAR_TEST FACTORIES_TEST",
    "search": "SEARCH_TEST",
    "sort": "SORT_TEST IS_SORTED_TEST",
    "stream_compaction": "STREAM_COMPACTION_TEST",
    "stream_compaction/filter": "FILTER_TEST",
    "strings": "STRINGS_TEST",
    "structs": "STRUCTS_TEST",
    "table": "TABLE_TEST",
    "text": "TEXT_TEST",
    "transform": "TRANSFORM_TEST ENCODE_TEST",
    "transform/encode.cu": "ENCODE_TEST",
    "transpose": "TRANSPOSE_TEST",
    "unary": "UNARY_TEST",
    "utilities": "core UTILITIES_TEST",
    "utilities/stream_pool.cpp": "STREAM_POOL_TEST",
    "utilities/type_dispatcher.cpp": "DISPATCHER_TEST",
    "utilities/traits.cpp": "TRAITS_TEST",
    "utilities/jit_amd_utilities.cpp": "JIT_PARSER_TEST ROW_IR_TEST TRANSFORM_TEST",
    "utilities/roaring_bitmap.cu": "ROARING_BITMAP_TEST",
    "io/cudftable.cpp": "CUDFTABLE_TEST",
    "io/functions.cpp": "CSV_TEST JSON_TEST ORC_TEST PARQUET_TEST",
}


def test_owners():
    """Index literal ConfigureTest calls. A source can belong to several binaries."""
    cmake = (CPP / "tests/CMakeLists.txt").read_text(encoding="utf-8")
    cmake = re.sub(r"#.*", "", cmake)
    owners = {}
    for name, args in re.findall(r"ConfigureTest\(\s*([A-Z0-9_]+)\s+([^)]*)\)", cmake):
        for source in args.split():
            if source.endswith((".cpp", ".cu")):
                owners.setdefault("cpp/tests/" + source, set()).add(name)
    return owners


def source_tests(relative):
    for candidate in (relative, *relative.parents):
        if str(candidate) in MODULES:
            return MODULES[str(candidate)].split()
    return ["core"]


def plan(paths, both=False):
    owners = test_owners()
    suites = set()
    for path in paths:
        file = PurePosixPath(path)
        if path.startswith(("docs/", "img/")) or file.suffix.lower() in {".md", ".rst"}:
            continue
        if file.name in {"LICENSE", "NOTICE.txt"}:
            continue
        if "gfx936" in path or "gfx938" in path:
            both = True
        if (
            path.startswith(("cpp/include/", "cmake/", "cpp/cmake/", "ci/", ".github/workflows/",
                             "cpp/scripts/dtk-hcu/", "cpp/scripts/dtk-gfx938/"))
            or file.name in {"CMakeLists.txt", "build.sh", "build-hcu.sh", "VERSION",
                             "RAPIDS_BRANCH", "versions.json", "install_hipdf.sh"}
            or file.suffix == ".cmake"
        ):
            both = True
            suites.add("core")

        if path.startswith("cpp/src/"):
            suites.update(source_tests(file.relative_to("cpp/src")))
        elif path in owners:
            suites.update(owners[path])
        elif path.startswith("cpp/tests/"):
            # Headers, deleted test files and helpers may not appear in ConfigureTest.
            relative = file.relative_to("cpp/tests")
            if relative.parts[0] == "io" and file.name.startswith("parquet"):
                suites.update(MODULES["io/parquet"].split())
            else:
                suites.update(source_tests(relative))
        elif path.startswith("cpp/include/"):
            # Keep the core checks and add the relevant module for public API changes.
            parts = [p for p in file.relative_to("cpp/include").with_suffix("").parts
                     if p not in {"cudf", "detail"}]
            if parts:
                key = {"reduction": "reductions", "sorting": "sort", "hashing": "hash",
                       "null_mask": "bitmask", "nvtext": "text", "tdigest": "quantiles",
                       "timezone": "datetime", "concatenate": "copying"}.get(parts[0], parts[0])
                if key == "io" and len(parts) > 1:
                    key = "io/" + parts[1].split("_")[0]
                suites.update(source_tests(PurePosixPath(key)))
        elif path.startswith("cpp/benchmarks/"):
            suites.add("benchmarks")
        elif path.startswith("python/") or path == "pyproject.toml":
            suites.add("python")
            for package in ("cudf_polars", "dask_cudf"):
                if path.startswith(f"python/{package}/"):
                    suites.add(package)
        else:
            suites.add("core")
    if both and not suites:
        suites.add("core")
    return bool(suites), ["gfx938", "gfx936"] if both else ["gfx938"], sorted(suites)


if __name__ == "__main__":
    both = "--both" in sys.argv
    paths = []
    if not both:
        changes = subprocess.check_output(
            ["git", "diff", "--no-renames", "--name-only", "-z", "HEAD^1", "HEAD"]
        )
        paths = [p.decode(errors="surrogateescape") for p in changes.split(b"\0") if p]
        # Architecture guards can also change inside otherwise generic files.
        both = bool(subprocess.check_output([
            "git", "diff", "--name-only", "-G(gfx93[68]|GFX93[68]|CUDF_HCU_ARCH)",
            "HEAD^1", "HEAD", "--", "cpp/src", "cpp/tests", ":(exclude)*.md", ":(exclude)*.rst",
        ]))
    hcu, targets, suites = plan(paths, both=both)
    print(f"hcu={str(hcu).lower()}")
    print(f"targets={json.dumps(targets)}")
    print(f"suites={' '.join(suites)}")
