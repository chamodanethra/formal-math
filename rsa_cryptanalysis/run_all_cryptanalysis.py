"""
Unified runner executing all RSA-2048 cryptanalysis & PQC urgency modules and saving results/summary.json.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "scripts"))

import rsa_core
s01 = importlib.import_module("01_gnfs_gpu_and_ai_limits")
s02 = importlib.import_module("02_formal_math_2026_bridges")
s03 = importlib.import_module("03_schnorr_lattice_and_svp")
s04 = importlib.import_module("04_coppersmith_and_deployed_rsa")
s05 = importlib.import_module("05_quantum_hndl_and_pqc_urgency")


def main() -> None:
    t_start = time.perf_counter()

    print("[0/5] Running rsa_core self-test (2048-bit keygen, Garner CRT, OAEP, exact LLL)...", flush=True)
    t0 = time.perf_counter()
    core_res = rsa_core.run_self_test()
    core_res["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    assert core_res.get("status") == "PASSED"

    print("[1/5] Running 01_gnfs_gpu_and_ai_limits...", flush=True)
    t0 = time.perf_counter()
    res1 = s01.run()
    res1["elapsed_sec"] = round(time.perf_counter() - t0, 3)

    print("[2/5] Running 02_formal_math_2026_bridges...", flush=True)
    t0 = time.perf_counter()
    res2 = s02.run()
    res2["runtime_seconds"] = round(time.perf_counter() - t0, 4)
    assert res2.get("status") == "PASSED"

    print("[3/5] Running 03_schnorr_lattice_and_svp...", flush=True)
    t0 = time.perf_counter()
    res3 = s03.run()
    res3["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    assert res3.get("status") == "PASSED"

    print("[4/5] Running 04_coppersmith_and_deployed_rsa...", flush=True)
    t0 = time.perf_counter()
    res4 = s04.run()
    res4["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    assert res4.get("status") == "PASSED"

    print("[5/5] Running 05_quantum_hndl_and_pqc_urgency...", flush=True)
    t0 = time.perf_counter()
    res5 = s05.run()
    res5["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    assert res5.get("status") == "PASSED"

    total_sec = round(time.perf_counter() - t_start, 3)
    summary = {
        "status": "ALL_PASSED",
        "total_elapsed_sec": total_sec,
        "modules": {
            "rsa_core_self_test": core_res,
            "script_01_gnfs_gpu_and_ai_limits": res1,
            "script_02_formal_math_2026_bridges": res2,
            "script_03_schnorr_lattice_and_svp": res3,
            "script_04_coppersmith_and_deployed_rsa": res4,
            "script_05_quantum_hndl_and_pqc_urgency": res5,
        },
    }

    out_dir = os.path.join(BASE_DIR, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"ALL_PASSED in {total_sec}s -> {out_path}")


if __name__ == "__main__":
    main()
