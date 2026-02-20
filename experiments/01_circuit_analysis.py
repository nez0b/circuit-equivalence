"""
01_circuit_analysis.py - Baseline analysis of peaked quantum circuits

Loads P6, P9, P10 QASM files and computes:
- Gate counts (1-qubit, 2-qubit, by type)
- Circuit depth
- Qubit count
- Qubit connectivity statistics
"""

import pyzx as zx
from qiskit import QuantumCircuit
import os
import json

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    "P6_low_hill": "P6_low_hill.qasm",
    "P9_grand_summit": "P9_grand_summit.qasm",
    "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}


def analyze_qiskit(name, filepath):
    """Analyze circuit using Qiskit."""
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    qc = QuantumCircuit.from_qasm_file(filepath)

    ops = qc.count_ops()
    print(f"\nQubits: {qc.num_qubits}")
    print(f"Depth:  {qc.depth()}")
    print(f"Total gates: {sum(ops.values())}")
    print(f"\nGate breakdown:")
    for gate, count in sorted(ops.items(), key=lambda x: -x[1]):
        print(f"  {gate:12s}: {count}")

    # Classify gates
    one_q = sum(c for g, c in ops.items() if g in ("u", "u3", "u2", "u1", "rz", "rx", "ry", "h", "s", "t", "sdg", "tdg", "id", "x", "y", "z"))
    two_q = sum(c for g, c in ops.items() if g in ("cz", "cx", "cnot", "rzz", "cphase", "swap"))
    print(f"\n1-qubit gates: {one_q}")
    print(f"2-qubit gates: {two_q}")
    print(f"2q/1q ratio:   {two_q/max(one_q,1):.3f}")

    return {
        "name": name,
        "qubits": qc.num_qubits,
        "depth": qc.depth(),
        "total_gates": sum(ops.values()),
        "1q_gates": one_q,
        "2q_gates": two_q,
        "ops": dict(ops),
    }


def analyze_pyzx(name, filepath):
    """Analyze circuit using PyZX."""
    print(f"\n--- PyZX Analysis for {name} ---")

    circ = zx.Circuit.load(filepath)
    g = circ.to_graph()

    print(f"PyZX vertices: {g.num_vertices()}")
    print(f"PyZX edges:    {g.num_edges()}")
    print(f"Gates:         {len(circ.gates)}")
    print(f"2-qubit gates: {circ.twoqubitcount()}")

    # Gate type breakdown from PyZX
    gate_types = {}
    for gate in circ.gates:
        gtype = type(gate).__name__
        gate_types[gtype] = gate_types.get(gtype, 0) + 1
    print(f"PyZX gate types: {gate_types}")

    return {
        "vertices": g.num_vertices(),
        "edges": g.num_edges(),
        "gates": len(circ.gates),
        "2q_gates": circ.twoqubitcount(),
        "gate_types": gate_types,
    }


def main():
    print("=" * 60)
    print("  PEAKED CIRCUIT ANALYSIS")
    print("=" * 60)

    results = {}
    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"WARNING: {filepath} not found, skipping")
            continue

        qiskit_info = analyze_qiskit(name, filepath)
        pyzx_info = analyze_pyzx(name, filepath)
        results[name] = {"qiskit": qiskit_info, "pyzx": pyzx_info}

    # Summary table
    print(f"\n\n{'='*60}")
    print(f"  SUMMARY TABLE")
    print(f"{'='*60}")
    print(f"{'Circuit':<25} {'Qubits':>7} {'Depth':>7} {'1Q':>7} {'2Q':>7} {'Total':>7} {'ZX Verts':>9}")
    print("-" * 75)
    for name, data in results.items():
        q = data["qiskit"]
        p = data["pyzx"]
        print(f"{name:<25} {q['qubits']:>7} {q['depth']:>7} {q['1q_gates']:>7} {q['2q_gates']:>7} {q['total_gates']:>7} {p['vertices']:>9}")


if __name__ == "__main__":
    main()
