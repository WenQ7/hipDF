#!/usr/local/bin/python3
"""Honor the DTK typedef spellings in generated C++, preserving Cython signature strings."""
import os, re, subprocess, sys, tempfile
from pathlib import Path
args=sys.argv[1:]
source=next((Path(a) for a in args if a.endswith(('.cxx','.cpp')) and 'pybuild/' in a),None)
if source is None or not source.is_file():
    os.execvp(args[0],args)
original=source.read_text()
pattern=r'"(?:\\.|[^"\\])*"|\b(?:enum|union) (hip(?:LaunchAttributeID|LaunchAttributeValue|MemRangeHandleType|StreamBatchMemOpType))\b'
updated=re.sub(pattern,lambda m:m.group(1) or m.group(),original)
if updated==original:
    os.execvp(args[0],args)
with tempfile.NamedTemporaryFile(mode='w',suffix=source.suffix,dir=source.parent) as tmp:
    tmp.write(updated)
    tmp.flush()
    args[args.index(str(source))]=tmp.name
    sys.exit(subprocess.call(args))
