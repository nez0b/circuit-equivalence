"""
12_bench_qiskit_zx.py — Benchmark qiskit-zx-transpiler (dlyongemallo)

Goal: Evaluate if zxpass handles our peaked circuits better than our manual PyZX/Qiskit pipelines.
"""

import os
import sys
import time
import warnings
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import PassManager

# Suppress warnings
warnings.filterwarnings("ignore")

# Add external repo to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "external", "qiskit-zx-transpiler"))
try:
    from zxpass import ZXPass
except ImportError:
    print("Error: Could not import zxpass. Ensure external/qiskit-zx-transpiler is available.")
    sys.exit(1)

import pyzx as zx

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    "P6_low_hill": "P6_low_hill.qasm",
    "P9_grand_summit": "P9_grand_summit.qasm",
    "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}

def full_reduce_optimize(c: zx.Circuit) -> zx.Circuit:
    g = c.to_graph()
    zx.full_reduce(g)
    return zx.extract.extract_circuit(g)

def teleport_reduce_optimize(c: zx.Circuit) -> zx.Circuit:
    g = c.to_graph()
    zx.teleport_reduce(g)
    return zx.extract.extract_circuit(g)

def run_benchmarks():
    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            continue

        print(f"\n{'='*60}")
        print(f"  Benchmarking qiskit-zx-transpiler: {name}")
        print(f"{'='*60}")

        # Load Original
        qc_orig = QuantumCircuit.from_qasm_file(filepath)
        ops_orig = sum(qc_orig.count_ops().values())
        print(f"Original: {ops_orig} gates")

        # --- Baseline: Qiskit Opt Level 3 ---
        print(f"\n[Baseline] Qiskit Opt Level 3...")
        start = time.time()
        qc_qiskit = transpile(qc_orig, basis_gates=['u3', 'cz'], optimization_level=3)
        t_qiskit = time.time() - start
        ops_qiskit = sum(qc_qiskit.count_ops().values())
        print(f"  Result: {ops_qiskit} gates ({t_qiskit:.2f}s) -> {(1 - ops_qiskit/ops_orig)*100:.1f}% reduction")

        # --- ZXPass (Default: full_reduce) ---
        print(f"\n[ZXPass] Default (full_reduce)...")
        start = time.time()
        pass_manager = PassManager(ZXPass())
        try:
            zx_qc = pass_manager.run(qc_orig)
            # Rebase to basis gates for fair comparison
            zx_qc_rebased = transpile(zx_qc, basis_gates=['u3', 'cz'], optimization_level=3)
            t_zx = time.time() - start
            ops_zx = sum(zx_qc_rebased.count_ops().values())
            print(f"  Result: {ops_zx} gates ({t_zx:.2f}s) -> {(1 - ops_zx/ops_orig)*100:.1f}% reduction")
        except Exception as e:
            print(f"  Failed: {e}")

        # --- ZXPass (teleport_reduce) ---
        print(f"\n[ZXPass] teleport_reduce...")
        start = time.time()
        pass_manager_tp = PassManager(ZXPass(teleport_reduce_optimize))
        try:
            zx_qc_tp = pass_manager_tp.run(qc_orig)
            zx_qc_tp_rebased = transpile(zx_qc_tp, basis_gates=['u3', 'cz'], optimization_level=3)
            t_tp = time.time() - start
            ops_tp = sum(zx_qc_tp_rebased.count_ops().values())
            print(f"  Result: {ops_tp} gates ({t_tp:.2f}s) -> {(1 - ops_tp/ops_orig)*100:.1f}% reduction")
        except Exception as e:
            print(f"  Failed: {e}")

if __name__ == "__main__":
    run_benchmarks()
