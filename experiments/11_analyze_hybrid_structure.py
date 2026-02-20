"""
11_analyze_hybrid_structure.py — Analyze structural differences between Original and Hybrid Optimized circuits.

Focus:
1. Re-generate "best" hybrid circuit for each benchmark.
2. Analyze:
   - 1q gate types (u3, rx, rz, h, t...)
   - 2q gate types (cz, cx)
   - Depth
   - Connectivity (implied by 2q gates)

Targets:
- P6: Qiskit Approx (0.999) [Winner] vs PyZX Full Reduce [Hybrid Candidate]
  (User asked for "Original and (qiskit+pyzx)opt", so I will include PyZX result)
- P9: PyZX Full Reduce (31% winner)
- P10: PyZX Full Reduce (96% winner - though likely invalid, structure is interesting)
"""

import os
import time
import numpy as np
import pyzx as zx
from qiskit import QuantumCircuit, transpile, qasm2
from qiskit.converters import circuit_to_dag
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    "P6_low_hill": "P6_low_hill.qasm",
    "P9_grand_summit": "P9_grand_summit.qasm",
    "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}

def qiskit_to_pyzx(qc):
    return zx.Circuit.from_qasm(qasm2.dumps(qc))

def pyzx_to_qiskit(zx_circ):
    return QuantumCircuit.from_qasm_str(zx_circ.to_qasm())

def analyze_structure(qc, label):
    """Print structural analysis of a QuantumCircuit."""
    ops = qc.count_ops()
    n_gates = sum(ops.values())
    depth = qc.depth()
    n_qubits = qc.num_qubits
    
    print(f"\n  --- Analysis: {label} ---")
    print(f"    Total Gates: {n_gates}")
    print(f"    Depth:       {depth}")
    print(f"    Qubits:      {n_qubits}")
    
    # 1q vs 2q breakdown
    gates_1q = 0
    gates_2q = 0
    detailed_1q = {}
    detailed_2q = {}
    
    for name, count in ops.items():
        # Check arity?
        # Qiskit doesn't easily give arity from count_ops keys (strings).
        # We know standard names.
        if name in ['cx', 'cz', 'ecr', 'swap', 'rzz']:
            gates_2q += count
            detailed_2q[name] = count
        elif name in ['u3', 'u2', 'u1', 'rx', 'ry', 'rz', 'h', 's', 'sdg', 't', 'tdg', 'x', 'y', 'z', 'measure', 'barrier']:
            if name in ['measure', 'barrier']: continue
            gates_1q += count
            detailed_1q[name] = count
        else:
            # Unknown or custom
            # Assume 1q for now or check?
            # Let's check explicitly if possible, but for simple analysis names are enough.
            if name.startswith('c') or name.startswith('mc'): # Control
                gates_2q += count # approximating
            else:
                gates_1q += count
                detailed_1q[name] = count

    print(f"    1-qubit Gates: {gates_1q}  {detailed_1q}")
    print(f"    2-qubit Gates: {gates_2q}  {detailed_2q}")
    if gates_2q > 0:
        print(f"    1q/2q Ratio:   {gates_1q/gates_2q:.2f}")

def run_analysis():
    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            continue

        print(f"\n{'='*60}")
        print(f"  Structure Analysis: {name}")
        print(f"{'='*60}")

        # 1. Original
        qc_orig = QuantumCircuit.from_qasm_file(filepath)
        analyze_structure(qc_orig, "Original")
        
        # 2. Hybrid / PyZX Optimized
        # Re-generating the "Best Hybrid" candidate.
        # For P6: User specifically asked for "(qiskit+pyzx)opt".
        # I'll run Approx -> PyZX Full (Pipeline B) which is a good representative.
        
        print(f"\n  Generating Hybrid (Qiskit Approx -> PyZX Full)...")
        # Step 1: Qiskit Approx
        qc_approx = transpile(qc_orig, basis_gates=['u3', 'cz'], optimization_level=3, approximation_degree=0.999)
        # analyze_structure(qc_approx, "Intermediate (Qiskit Approx)") # Optional
        
        # Step 2: PyZX Full Reduce
        g = qiskit_to_pyzx(qc_approx).to_graph()
        zx.full_reduce(g)
        zx_circ = zx.extract_circuit(g)
        qc_hybrid = pyzx_to_qiskit(zx_circ)
        
        # Transpile back to standard basis to make comparison fair?
        # User wants to know "gate counts (why types)".
        # PyZX output is usually Clifford+T (cx, h, t, s, x, z).
        # Qiskit output is usually u3, cz (or cx).
        # Comparing apples to oranges if we don't normalize basis.
        # BUT maybe user WANTS to see the Clifford+T structure from PyZX?
        # "1q and 2q (why types)" implies interest in types.
        
        # I will analyze the raw PyZX output (Clifford+T) AND the rebased output (U3+CZ).
        analyze_structure(qc_hybrid, "Hybrid (Raw PyZX Output: Clifford+T)")
        
        qc_hybrid_trans = transpile(qc_hybrid, basis_gates=['u3', 'cz'], optimization_level=3)
        analyze_structure(qc_hybrid_trans, "Hybrid (Rebased: U3+CZ)")

if __name__ == "__main__":
    run_analysis()
