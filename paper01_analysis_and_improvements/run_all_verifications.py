#!/usr/bin/env python3
"""
Unified Verification Runner
===========================
Imports and runs all five verification modules:
  - scripts/01_quantum_simulation.py
  - scripts/02_part1_part5_bounds.py
  - scripts/03_part3_constants_and_weyl.py
  - scripts/04_part2_mlwe_and_decoding.py
  - scripts/05_part4_ideals_dag.py

Verifies 100% assertion pass and serializes all results into
`results/summary.json`.
"""

import importlib.util
import json
import os
import sys
import time
from typing import Dict


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(ROOT_DIR, "scripts")
RESULTS_PATH = os.path.join(ROOT_DIR, "results", "summary.json")


def load_and_run(script_name: str) -> Dict:
    path = os.path.join(SCRIPTS_DIR, script_name)
    spec = importlib.util.spec_from_file_location(script_name[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t0 = time.perf_counter()
    res = mod.run()
    dt = time.perf_counter() - t0
    return {"elapsed_sec": round(dt, 3), "data": res}


def main() -> None:
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    modules = [
        ("01_quantum_simulation.py", "script_01_quantum_simulation"),
        ("02_part1_part5_bounds.py", "script_02_part1_part5_bounds"),
        ("03_part3_constants_and_weyl.py", "script_03_part3_constants_and_weyl"),
        ("04_part2_mlwe_and_decoding.py", "script_04_part2_mlwe_and_decoding"),
        ("05_part4_ideals_dag.py", "script_05_part4_ideals_dag"),
    ]
    summary = {"status": "ALL_PASSED", "modules": {}}
    total_t0 = time.perf_counter()
    for fname, key in modules:
        print(f"Running {fname} ...", flush=True)
        out = load_and_run(fname)
        summary["modules"][key] = out
        print(f"  PASSED ({out['elapsed_sec']}s)", flush=True)

    summary["total_elapsed_sec"] = round(time.perf_counter() - total_t0, 3)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {RESULTS_PATH} (total {summary['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
