"""
08_qiskit_advanced_passes.py — Advanced Qiskit Transpiler Optimizations

Focus:
1. InverseCancellation: Identify and remove self-inverse gate sequences.
2. CommutativeCancellation: Aggressively cancel commuting gates.
3. RemoveBarriers / RemoveIdentity: Cleanup.
4. UnitarySynthesis (in separate script/next phase, or included here for simplicity)

The goal is to see if we can trigger the "collapse" of identity blocks
that might be obscured by swaps or other gates.
"""

import os
import time
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import PassManager, CouplingMap
from qiskit.transpiler.passes import (
    InverseCancellation,
    CommutativeCancellation,
    RemoveBarriers,
    Optimize1qGatesDecomposition,
    Collect2qBlocks,
    ConsolidateBlocks,
    UnitarySynthesis,
    Depth,
    Size,
    OptimizeSwapBeforeMeasure
)
from qiskit.circuit.library import CXGate, CZGate, U3Gate, HGate, SGate, TGate

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    # "P6_low_hill": "P6_low_hill.qasm",  # Focus on P9/P10 first
    "P9_grand_summit": "P9_grand_summit.qasm",
    "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}

def get_inverse_cancellation_pm():
    """Pass manager focused on cancelling self-inverses."""
    # Define gates that are self-inverse or pairs
    # Note: CZ and CX are self-inverse.
    # H is self-inverse.
    # S and Sdg are inverses. T and Tdg are inverses.
    # We need to provide specific gate instances to InverseCancellation?
    # Actually InverseCancellation takes a list of (gate_instance, inverse_gate_instance) tuples
    # OR a list of self-inverse gate instances.
    
    # Common self-inverses
    self_inverses = [
        CXGate(), 
        CZGate(), 
        HGate(),
    ]
    
    # Pairs (gate, inverse)
    inverse_pairs = [
        # (SGate(), SdgGate()), # SdgGate not easily imported? 
        # Actually Qiskit's InverseCancellation might need exact gate objects
        # For U3, it's harder because parameters matter.
    ]
    
    pm = PassManager()
    pm.append(InverseCancellation(self_inverses))
    # pm.append(InverseCancellation(inverse_pairs)) # If we had them
    return pm

def get_commutative_cancellation_pm():
    """Pass manager for commuting gates."""
    pm = PassManager()
    pm.append(CommutativeCancellation())
    return pm

def get_unitary_synthesis_pm(basis_gates):
    """Pass manager for re-synthesizing blocks."""
    pm = PassManager()
    pm.append(Collect2qBlocks())
    pm.append(ConsolidateBlocks(basis_gates=basis_gates))
    pm.append(UnitarySynthesis(basis_gates=basis_gates, approximation_degree=0.999)) # Approx synthesis!
    pm.append(Optimize1qGatesDecomposition(basis=basis_gates))
    return pm

def run_advanced_experiments():
    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"Skipping {name}: file not found")
            continue

        print(f"\nSaved current metrics for {name}...")
        qc = QuantumCircuit.from_qasm_file(filepath)
        n = qc.num_qubits
        original_ops = sum(qc.count_ops().values())
        print(f"  Original: {original_ops} gates")
        
        # 1. Decompose to ['u3', 'cx'] (Standard basis) first
        print(f"  Decomposing to ['u3', 'cx']...")
        qc_cx = transpile(qc, basis_gates=['u3', 'cx'], optimization_level=1)
        ops_cx = sum(qc_cx.count_ops().values())
        print(f"    Baselines (CX): {ops_cx} gates")

        # 2. Pipeline: Commutative -> 1q Opt -> RemoveDiagonal
        pm_opt = PassManager([
            CommutativeCancellation(),
            Optimize1qGatesDecomposition(basis=['u3', 'cx']),
            # RemoveDiagonalGatesBeforeMeasure(), # Not available in basic pass manager?
            # It's 'OptimizeSwapBeforeMeasure' usually.
            # Let's try to add a barrier remover too.
            RemoveBarriers(),
        ])
        
        start = time.time()
        qc_opt = pm_opt.run(qc_cx)
        t_opt = time.time() - start
        ops_opt = sum(qc_opt.count_ops().values())
        print(f"  Commutative+1qOpt: {ops_opt} gates ({t_opt:.2f}s) -> {(1 - ops_opt/original_ops)*100:.1f}% reduction")
        
        # 3. Unitary Synthesis (Resynthesis) on Optimized Circuit
        # We need to collect blocks first.
        # Approximation degree: 0.999 (conservative)
        print(f"  Running UnitarySynthesis (approx=0.999)...")
        pm_syn = PassManager([
            Collect2qBlocks(),
            ConsolidateBlocks(basis_gates=['u3', 'cx']),
            UnitarySynthesis(basis_gates=['u3', 'cx'], approximation_degree=0.999),
            Optimize1qGatesDecomposition(basis=['u3', 'cx']),
        ])
        
        start = time.time()
        qc_syn = pm_syn.run(qc_opt)
        t_syn = time.time() - start
        ops_syn = sum(qc_syn.count_ops().values())
        print(f"  UnitarySynthesis Result: {ops_syn} gates ({t_syn:.2f}s) -> {(1 - ops_syn/original_ops)*100:.1f}% reduction")
        
        # 4. Try Aggressive Approximation (0.99)
        if ops_syn == ops_opt: # If 0.999 did nothing, try harder
            print(f"  Trying Aggressive Synthesis (approx=0.99)...")
            pm_agg = PassManager([
                Collect2qBlocks(),
                ConsolidateBlocks(basis_gates=['u3', 'cx'], force_consolidate=True),
                UnitarySynthesis(basis_gates=['u3', 'cx'], approximation_degree=0.99),
                Optimize1qGatesDecomposition(basis=['u3', 'cx']),
            ])
            qc_agg = pm_agg.run(qc_opt)
            ops_agg = sum(qc_agg.count_ops().values())
            print(f"  Aggressive Result: {ops_agg} gates -> {(1 - ops_agg/original_ops)*100:.1f}% reduction")

        # 5. Try Linear Topology Mapping (Force Swaps)
        # Maybe forcing swaps will unravel something?
        print(f"  Trying Linear Topology Mapping (Heavy Optimization)...")
        coupling_map = CouplingMap.from_line(n)
        try:
            qc_lin = transpile(qc, coupling_map=coupling_map, optimization_level=3, approximation_degree=0.999)
            ops_lin = sum(qc_lin.count_ops().values())
            print(f"  Linear Result: {ops_lin} gates -> {(1 - ops_lin/original_ops)*100:.1f}% reduction (vs original)")
        except Exception as e:
            print(f"  Linear Mapping Failed: {e}")

if __name__ == "__main__":
    run_advanced_experiments()
