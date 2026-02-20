"""
09_hybrid_optimization.py — Hybrid Qiskit + PyZX Optimization Pipelines

Goal: Leverage complementary strengths.
1. Qiskit Approx (0.999) -> PyZX: Smooth out noise to expose structure?
2. PyZX Full Reduce -> Qiskit Approx (0.999): Re-collapse PyZX's inflated Clifford+T into dense gates?

Pipelines:
- A: Qiskit(Approx) -> PyZX(Teleport)
- B: Qiskit(Approx) -> PyZX(Full)
- C: PyZX(Full) -> Qiskit(Approx) ["The Cruncher"]
- D: PyZX(Full) -> Qiskit(Opt3) [Cleanup]
"""

import os
import time
import pyzx as zx
from qiskit import QuantumCircuit, transpile
import warnings
# Suppress Qiskit/PyZX warnings
warnings.filterwarnings("ignore")

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    "P6_low_hill": "P6_low_hill.qasm",
    "P9_grand_summit": "P9_grand_summit.qasm",
    "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}

from qiskit import qasm2

def qiskit_to_pyzx(qc):
    """Convert Qiskit circuit to PyZX circuit via QASM string."""
    return zx.Circuit.from_qasm(qasm2.dumps(qc))

def pyzx_to_qiskit(zx_circ):
    """Convert PyZX circuit to Qiskit circuit via QASM string."""
    return QuantumCircuit.from_qasm_str(zx_circ.to_qasm())

def run_hybrid_experiments():
    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"Skipping {name}: file not found")
            continue

        print(f"\n{'='*60}")
        print(f"  Hybrid Optimization: {name}")
        print(f"{'='*60}")

        # Load Original
        qc_orig = QuantumCircuit.from_qasm_file(filepath)
        ops_orig = sum(qc_orig.count_ops().values())
        print(f"Original: {ops_orig} gates")

        # --- Baseline 1: Qiskit Approx (0.999) ---
        print(f"\n[Baseline 1] Qiskit Approx(0.999)...")
        start = time.time()
        qc_approx = transpile(qc_orig, basis_gates=['u3', 'cz'], optimization_level=3, approximation_degree=0.999)
        t_approx = time.time() - start
        ops_approx = sum(qc_approx.count_ops().values())
        print(f"  Result: {ops_approx} gates ({t_approx:.2f}s) -> {(1 - ops_approx/ops_orig)*100:.1f}% reduction")

        # --- Baseline 2: PyZX Full Reduce ---
        print(f"\n[Baseline 2] PyZX Full Reduce...")
        g = zx.Circuit.from_qasm_file(filepath).to_graph()
        start = time.time()
        zx.full_reduce(g)
        t_pyzx = time.time() - start
        
        # Extract
        zx_circ_full = zx.extract_circuit(g)
        # Convert to Qiskit to count gates reliably in standard basis
        qc_pyzx_full = pyzx_to_qiskit(zx_circ_full)
        # Transpile to basis to be fair
        qc_pyzx_full_trans = transpile(qc_pyzx_full, basis_gates=['u3', 'cz'], optimization_level=3)
        ops_pyzx = sum(qc_pyzx_full_trans.count_ops().values())
        print(f"  Result (rebased): {ops_pyzx} gates ({t_pyzx:.2f}s) -> {(1 - ops_pyzx/ops_orig)*100:.1f}% reduction")


        # --- Pipeline A: Qiskit Approx -> PyZX Teleport ---
        print(f"\n[Pipeline A] Qiskit Approx(0.999) -> PyZX Teleport...")
        # Start with approx circuit
        g_a = qiskit_to_pyzx(qc_approx).to_graph()
        start = time.time()
        zx.teleport_reduce(g_a)
        zx_circ_a = zx.extract_circuit(g_a)
        qc_a = pyzx_to_qiskit(zx_circ_a)
        qc_a = transpile(qc_a, basis_gates=['u3', 'cz'], optimization_level=3)
        t_a = time.time() - start
        ops_a = sum(qc_a.count_ops().values())
        print(f"  Result: {ops_a} gates ({t_a:.2f}s) -> {(1 - ops_a/ops_orig)*100:.1f}% reduction")


        # --- Pipeline B: Qiskit Approx -> PyZX Full ---
        print(f"\n[Pipeline B] Qiskit Approx(0.999) -> PyZX Full...")
        g_b = qiskit_to_pyzx(qc_approx).to_graph()
        start = time.time()
        zx.full_reduce(g_b)
        zx_circ_b = zx.extract_circuit(g_b)
        qc_b = pyzx_to_qiskit(zx_circ_b)
        qc_b = transpile(qc_b, basis_gates=['u3', 'cz'], optimization_level=3)
        t_b = time.time() - start
        ops_b = sum(qc_b.count_ops().values())
        print(f"  Result: {ops_b} gates ({t_b:.2f}s) -> {(1 - ops_b/ops_orig)*100:.1f}% reduction")


        # --- Pipeline C: PyZX Full -> Qiskit Approx ("The Cruncher") ---
        print(f"\n[Pipeline C] PyZX Full -> Qiskit Approx(0.999)...")
        # Start with PyZX Full output (qc_pyzx_full)
        # Note: qc_pyzx_full was already transpiled to basis.
        # But let's run approximation on it.
        start = time.time()
        # We assume qc_pyzx_full is Clifford+T heavy.
        # We approximate it to collapse that structure into dense U3s.
        qc_c = transpile(qc_pyzx_full, basis_gates=['u3', 'cz'], optimization_level=3, approximation_degree=0.999)
        t_c = time.time() - start
        ops_c = sum(qc_c.count_ops().values())
        print(f"  Result: {ops_c} gates ({t_c:.2f}s) -> {(1 - ops_c/ops_orig)*100:.1f}% reduction")

        
        # --- Pipeline D: PyZX Full -> Qiskit Approx Aggressive (0.99) ---
        print(f"\n[Pipeline D] PyZX Full -> Qiskit Approx(0.99)...")
        start = time.time()
        qc_d = transpile(qc_pyzx_full, basis_gates=['u3', 'cz'], optimization_level=3, approximation_degree=0.99)
        t_d = time.time() - start
        ops_d = sum(qc_d.count_ops().values())
        print(f"  Result: {ops_d} gates ({t_d:.2f}s) -> {(1 - ops_d/ops_orig)*100:.1f}% reduction")

if __name__ == "__main__":
    run_hybrid_experiments()
