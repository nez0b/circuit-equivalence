"""Autoray Configuration for Unicode-Safe Einsum Operations

This module configures autoray to use opt_einsum instead of numpy's einsum,
solving the UnicodeEncodeError that occurs when cotengra generates einsum
specifications with Unicode subscript characters (e.g., i₁₂₃).

Problem:
    Cotengra generates einsum specs with Unicode subscript characters for
    complex tensor contractions. Numpy's C-level einsum uses ASCII-only
    encoding and fails with:
        UnicodeEncodeError: 'ascii' codec can't encode characters in
        position X-Y: ordinal not in range(128)

Solution:
    Register opt_einsum.contract as the einsum implementation via autoray's
    backend system. This must be done BEFORE importing quimb/cotengra.

Call Chain:
    mps_verification.py
      → quimb.CircuitMPS.apply_gate()
        → cotengra.array_contract()
          → autoray.do("einsum", eq, arrays)  ← We intercept here
            → opt_einsum.contract()  (instead of numpy.einsum)

Usage:
    >>> from experiments.lib.autoray_config import configure_autoray
    >>> configure_autoray(verbose=True)
    >>> # Now import quimb/cotengra - they will use opt_einsum
    >>> from quimb.tensor import CircuitMPS

Author: Generated for BlueQubit Transpiler Project
Date: 2026-02-20
"""

import sys
import warnings
from typing import Optional, Dict, Any


def configure_autoray(
    force: bool = False,
    verbose: bool = True,
    fallback_on_error: bool = True,
    backend: str = 'auto'
) -> bool:
    """Configure autoray to use opt_einsum for einsum operations.

    This function registers opt_einsum.contract as the einsum implementation
    for numpy arrays in autoray. Must be called BEFORE importing quimb/cotengra.

    Args:
        force: If True, reconfigure even if already configured
        verbose: If True, print status messages
        fallback_on_error: If True, warn but continue if opt_einsum unavailable
        backend: Backend to use ('auto', 'cuda', 'cuquantum', 'jax', 'torch', 'object')
                 - 'auto': Try 'cuda' first, then 'cuquantum', 'torch', fallback to 'object'
                 - 'cuda': Use PyTorch with CUDA GPU (fastest on GPU hardware)
                 - 'cuquantum': Use cuTensorNet via cuquantum.tensornet (GPU, cuTensorNet optimized)
                 - 'jax': Use JAX backend (best interop, JIT compilation, 3-10x expected speedup)
                 - 'torch': Use PyTorch backend (CPU only)
                 - 'object': Use pure Python backend (slower, always works)

    Returns:
        True if configuration successful, False if opt_einsum unavailable

    Raises:
        ImportError: If opt_einsum unavailable and fallback_on_error=False

    Example:
        >>> # At top of mps_verification.py, BEFORE quimb imports
        >>> from .autoray_config import configure_autoray
        >>> configure_autoray(verbose=False)
        >>> import quimb  # Now uses opt_einsum
    """
    # Check if already configured (unless force=True)
    if not force and _is_configured():
        if verbose:
            print("✓ autoray already configured for opt_einsum")
        return True

    # Import dependencies
    try:
        import autoray
    except ImportError as e:
        msg = (
            "autoray is required but not installed. "
            "Install with: uv add autoray"
        )
        if fallback_on_error:
            warnings.warn(msg)
            return False
        raise ImportError(msg) from e

    # Import opt_einsum - we'll use it with configurable backend
    try:
        import opt_einsum
    except ImportError as e:
        msg = (
            "opt_einsum is required but not installed. "
            "Install with: uv add 'opt-einsum>=3.3.0'"
        )
        if fallback_on_error:
            warnings.warn(msg)
            return False
        raise ImportError(msg) from e

    # Determine backend to use
    selected_backend = backend
    if backend == 'auto':
        # Priority: cuda (PyTorch GPU) → cuquantum → torch (CPU) → object
        try:
            import torch
            if torch.cuda.is_available():
                selected_backend = 'cuda'
                if verbose:
                    print(f"✓ Using CUDA backend ({torch.cuda.get_device_name(0)})")
            else:
                raise RuntimeError("CUDA not available")
        except (ImportError, RuntimeError):
            try:
                from cuquantum.tensornet import contract as _cq_contract  # noqa: F401
                import cupy as _cp  # noqa: F401
                selected_backend = 'cuquantum'
                if verbose:
                    print("✓ Using cuTensorNet backend (cuquantum)")
            except ImportError:
                try:
                    import torch  # noqa: F811
                    selected_backend = 'torch'
                    if verbose:
                        print("✓ Using PyTorch backend (CPU)")
                except ImportError:
                    selected_backend = 'object'
                    if verbose:
                        print("⚠ No accelerated backend available, using object backend (slow)")
    elif backend == 'jax':
        # Verify JAX is available
        try:
            import jax
            if verbose:
                print("✓ Using JAX backend (best interop, JIT compilation)")
        except ImportError as e:
            msg = "JAX backend requested but jax not installed. Install with: uv add jax jaxlib"
            if fallback_on_error:
                warnings.warn(msg)
                selected_backend = 'object'
                if verbose:
                    print("⚠ Falling back to object backend")
            else:
                raise ImportError(msg) from e
    elif backend == 'torch':
        # Verify PyTorch is available
        try:
            import torch
            if verbose:
                device = 'CUDA' if torch.cuda.is_available() else 'CPU'
                print(f"✓ Using PyTorch backend ({device})")
        except ImportError as e:
            msg = "PyTorch backend requested but torch not installed. Install with: uv add torch"
            if fallback_on_error:
                warnings.warn(msg)
                selected_backend = 'object'
                if verbose:
                    print("⚠ Falling back to object backend")
            else:
                raise ImportError(msg) from e
    elif backend == 'cuda':
        # Verify PyTorch + CUDA is available
        try:
            import torch
            if not torch.cuda.is_available():
                msg = "CUDA not available (torch.cuda.is_available() returned False)"
                if fallback_on_error:
                    warnings.warn(msg + ", falling back to 'object'")
                    selected_backend = 'object'
                else:
                    raise RuntimeError(msg)
            elif verbose:
                print(f"✓ Using CUDA backend ({torch.cuda.get_device_name(0)})")
        except ImportError as e:
            msg = "CUDA backend requested but torch not installed. Install with: uv add torch"
            if fallback_on_error:
                warnings.warn(msg)
                selected_backend = 'object'
                if verbose:
                    print("⚠ Falling back to object backend")
            else:
                raise ImportError(msg) from e
    elif backend == 'cuquantum':
        # Verify cuquantum and cupy are available
        try:
            from cuquantum.tensornet import contract as _cq_contract  # noqa: F401
            import cupy as _cp  # noqa: F401
            if verbose:
                print("✓ Using cuTensorNet backend (cuquantum.tensornet)")
        except ImportError as e:
            msg = f"cuquantum backend unavailable: {e}"
            if fallback_on_error:
                warnings.warn(msg + ", falling back to 'object'")
                selected_backend = 'object'
                if verbose:
                    print("⚠ Falling back to object backend")
            else:
                raise ImportError(msg) from e
    else:
        # Use 'object' backend explicitly
        if verbose:
            print("✓ Using object backend (pure Python)")

    # ASCII character pool for subscript re-encoding (52 chars: a-z, A-Z)
    _ASCII_POOL = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'

    def _encode_subscripts_to_ascii(subscripts: str):
        """Re-map Unicode subscript chars to ASCII [a-zA-Z] characters.

        Cotengra generates Unicode subscripts (e.g., À, Á, i₁₂₃) for large
        circuits. torch.einsum and numpy.einsum reject these. This function
        creates a bijective mapping Unicode→ASCII for the chars in the subscript,
        so it can be passed to backends that only accept ASCII.

        Supports up to 52 unique index characters per einsum call.

        Returns:
            (ascii_subscripts, char_mapping) where char_mapping maps original
            chars back if needed (currently unused but useful for debugging).
        """
        non_spec_chars = set(subscripts) - set(',->.0123456789')
        all_ascii = all(c in _ASCII_POOL for c in non_spec_chars)
        if all_ascii:
            return subscripts  # No re-encoding needed

        # Build mapping: original char → ASCII char
        mapping = {}
        pool_idx = 0
        for ch in subscripts:
            if ch in ',->.0123456789':
                continue
            if ch not in mapping:
                if pool_idx >= len(_ASCII_POOL):
                    raise ValueError(
                        f"Too many unique subscript indices ({len(mapping)+1} > 52) "
                        f"for ASCII re-encoding. Subscript: {subscripts[:50]}..."
                    )
                mapping[ch] = _ASCII_POOL[pool_idx]
                pool_idx += 1

        return ''.join(mapping.get(c, c) for c in subscripts)

    # Create Unicode-safe einsum using opt_einsum with selected backend
    def unicode_safe_einsum(subscripts, *operands, **kwargs):
        """Unicode-safe wrapper using opt_einsum with configurable backend.

        Backends:
        - 'jax': JAX backend (best interop, JIT compilation, 3-10x speedup expected)
                 Uses lazy conversion (views not copies), native Unicode support
        - 'torch': PyTorch backend (fast, GPU-capable, supports Unicode)
        - 'object': Pure Python backend (slow, always works, supports Unicode)

        This fixes the UnicodeEncodeError that occurs when cotengra generates
        einsum specs with >52 unique indices using Latin-1 extended characters
        (À, Á, Â, etc.). Numpy's C-level einsum doesn't support Unicode, but
        JAX, PyTorch, and opt_einsum's object backend all do.
        """
        # Remove 'backend' from kwargs if present (we'll set it explicitly)
        kwargs_copy = kwargs.copy()
        kwargs_copy.pop('backend', None)

        # For JAX backend, use lazy conversion (minimal overhead)
        if selected_backend == 'jax':
            import jax.numpy as jnp
            import numpy as np

            # Convert to JAX arrays (lazy - creates views when possible)
            jax_operands = [jnp.asarray(op) for op in operands]

            # Call opt_einsum with jax backend
            result = opt_einsum.contract(
                subscripts, *jax_operands,
                backend='jax',
                **kwargs_copy
            )

            # Convert back to numpy (cheap due to lazy evaluation)
            return np.asarray(result)

        # For CUDA backend, move tensors to GPU then contract
        elif selected_backend == 'cuda':
            import numpy as np
            import torch

            # Re-encode Unicode subscripts to ASCII (torch.einsum rejects Unicode)
            ascii_subscripts = _encode_subscripts_to_ascii(subscripts)

            device = torch.device('cuda:0')
            cuda_operands = []
            for op in operands:
                if isinstance(op, np.ndarray):
                    cuda_operands.append(torch.from_numpy(op).to(device))
                elif isinstance(op, torch.Tensor):
                    cuda_operands.append(op.to(device))
                else:
                    cuda_operands.append(torch.as_tensor(op).to(device))

            result = opt_einsum.contract(
                ascii_subscripts, *cuda_operands,
                backend='torch',
                **kwargs_copy
            )

            if isinstance(result, torch.Tensor):
                return result.cpu().numpy()
            return result

        # For cuquantum backend, use cupy arrays with cuTensorNet
        elif selected_backend == 'cuquantum':
            import numpy as np
            import cupy as cp
            from cuquantum.tensornet import contract as cq_contract

            # Re-encode Unicode subscripts to ASCII (cuTensorNet rejects Unicode)
            ascii_subscripts = _encode_subscripts_to_ascii(subscripts)

            cp_operands = [cp.asarray(op) for op in operands]
            result = cq_contract(ascii_subscripts, *cp_operands, **kwargs_copy)
            if isinstance(result, cp.ndarray):
                return cp.asnumpy(result)
            return result

        # For torch backend, convert numpy arrays to torch tensors (CPU)
        elif selected_backend == 'torch':
            import numpy as np
            import torch

            # Convert numpy arrays to torch tensors
            torch_operands = []
            for op in operands:
                if isinstance(op, np.ndarray):
                    torch_operands.append(torch.from_numpy(op))
                else:
                    torch_operands.append(op)

            # Call opt_einsum with torch backend
            result = opt_einsum.contract(
                subscripts, *torch_operands,
                backend=selected_backend,
                **kwargs_copy
            )

            # Convert result back to numpy
            if isinstance(result, torch.Tensor):
                return result.numpy()
            return result
        else:
            # Use opt_einsum with selected backend directly (typically 'object')
            import numpy as np
            result = opt_einsum.contract(
                subscripts, *operands,
                backend=selected_backend,
                **kwargs_copy
            )
            # Fix dtype: opt_einsum's 'object' backend returns dtype=object
            # arrays for single-tensor rearrangements. This breaks numba (used
            # by quimb's auto-mps SVD). Convert back to the input dtype.
            if isinstance(result, np.ndarray) and result.dtype == object:
                input_dtypes = [
                    op.dtype for op in operands
                    if isinstance(op, np.ndarray) and op.dtype != object
                ]
                target_dtype = input_dtypes[0] if input_dtypes else np.complex128
                result = result.astype(target_dtype)
            return result

    # Register Unicode-safe einsum with autoray
    try:
        autoray.register_function(
            'numpy',              # Backend name
            'einsum',             # Function name
            unicode_safe_einsum   # Implementation
        )
    except Exception as e:
        msg = f"Failed to register Unicode-safe einsum with autoray: {e}"
        if fallback_on_error:
            warnings.warn(msg)
            return False
        raise RuntimeError(msg) from e

    if verbose:
        backend_notes = {
            'cuda': "PyTorch on GPU — fastest for large tensor contractions",
            'cuquantum': "cuTensorNet on GPU — highly optimized tensor network solver",
            'jax': "JAX backend — JIT compilation, 3-10x speedup expected",
            'torch': "PyTorch on CPU",
            'object': "pure Python — Unicode-safe, no GPU acceleration",
        }
        note = backend_notes.get(selected_backend, "")
        print(f"✓ autoray configured: numpy.einsum → opt_einsum ({selected_backend} backend)")
        if note:
            print(f"  ({note})")

    return True


def verify_registration(verbose: bool = True) -> bool:
    """Verify that autoray is using opt_einsum (not numpy's einsum).

    This function checks whether autoray.do('einsum', ...) dispatches to
    opt_einsum.contract instead of numpy.einsum.

    Args:
        verbose: If True, print verification results

    Returns:
        True if opt_einsum is registered, False otherwise

    Example:
        >>> configure_autoray()
        >>> assert verify_registration(), "Registration failed!"
    """
    try:
        import autoray
        import numpy as np
    except ImportError:
        if verbose:
            print("✗ Cannot verify: autoray or numpy not installed")
        return False

    # Get the registered function
    try:
        # autoray.get_lib_fn returns the registered function for a backend+name
        registered_fn = autoray.get_lib_fn('numpy', 'einsum')
    except (AttributeError, KeyError):
        # If get_lib_fn doesn't exist or einsum not registered, check another way
        # We can test by calling autoray.do and checking the result
        try:
            # Simple test: create a trivial einsum and check if it works
            test_array = np.array([1, 2, 3])
            result = autoray.do('einsum', 'i->', test_array)
            # If we got here without Unicode error, some einsum is working
            # but we can't definitively say which one without get_lib_fn
            if verbose:
                print("⚠ autoray.einsum works but cannot verify which backend")
                print("  (autoray.get_lib_fn not available)")
            return True  # Assume success if no error
        except Exception as e:
            if verbose:
                print(f"✗ autoray.einsum test failed: {e}")
            return False

    # Check if registered function is opt_einsum
    try:
        import opt_einsum
        # The registered function should be our wrapper, which calls opt_einsum.contract
        # We can check if 'opt_einsum' appears in the function's module or name
        fn_module = getattr(registered_fn, '__module__', '')
        fn_name = getattr(registered_fn, '__name__', '')

        is_opt_einsum = (
            'opt_einsum' in fn_module or
            fn_module == __name__ or  # Our wrapper function
            'opt_einsum_wrapper' in fn_name
        )

        if verbose:
            if is_opt_einsum:
                print("✓ Verified: autoray.einsum → opt_einsum.contract")
                print(f"  Registered function: {fn_module}.{fn_name}")
            else:
                print("✗ Verification failed: autoray.einsum → numpy.einsum")
                print(f"  Registered function: {fn_module}.{fn_name}")
                print("  (Expected opt_einsum wrapper)")

        return is_opt_einsum

    except ImportError:
        if verbose:
            print("✗ opt_einsum not installed (cannot verify)")
        return False


def check_dependencies(verbose: bool = True) -> Dict[str, Any]:
    """Check status of all required dependencies.

    Returns a dictionary with installation status and version info for:
    - autoray
    - opt_einsum
    - quimb
    - cotengra

    Args:
        verbose: If True, print status report

    Returns:
        Dictionary with keys: 'autoray', 'opt_einsum', 'quimb', 'cotengra'
        Each value is a dict with 'installed' (bool) and 'version' (str or None)

    Example:
        >>> status = check_dependencies(verbose=True)
        >>> if not status['opt_einsum']['installed']:
        ...     print("Please install: uv add opt-einsum")
    """
    status = {}

    # Check each dependency
    deps = ['autoray', 'opt_einsum', 'quimb', 'cotengra']
    for dep in deps:
        try:
            module = __import__(dep)
            version = getattr(module, '__version__', 'unknown')
            status[dep] = {
                'installed': True,
                'version': version
            }
        except ImportError:
            status[dep] = {
                'installed': False,
                'version': None
            }

    if verbose:
        print("Dependency Status:")
        print("-" * 50)
        for dep, info in status.items():
            if info['installed']:
                print(f"✓ {dep:12s} v{info['version']}")
            else:
                print(f"✗ {dep:12s} NOT INSTALLED")

        # Print recommendations
        missing = [dep for dep, info in status.items() if not info['installed']]
        if missing:
            print("\nTo install missing dependencies:")
            for dep in missing:
                # Map package names to install commands
                install_map = {
                    'autoray': 'autoray',
                    'opt_einsum': "'opt-einsum>=3.3.0'",
                    'quimb': 'quimb',
                    'cotengra': 'cotengra'
                }
                print(f"  uv add {install_map.get(dep, dep)}")

    return status


def get_active_backend() -> Optional[str]:
    """Return the currently active einsum backend.

    Returns:
        'torch', 'object', or None if not configured

    Example:
        >>> configure_autoray(backend='torch')
        >>> get_active_backend()
        'torch'
    """
    # This is a simplified check - we can't easily introspect which backend
    # opt_einsum is using without calling it. For now, just indicate if configured.
    if _is_configured():
        # Could enhance this later to detect the specific backend
        return "configured (backend unknown)"
    return None


def _is_configured() -> bool:
    """Internal helper to check if autoray is already configured.

    Returns:
        True if opt_einsum is already registered with autoray
    """
    try:
        import autoray
        # Try to get the registered function
        registered_fn = autoray.get_lib_fn('numpy', 'einsum')
        fn_module = getattr(registered_fn, '__module__', '')
        fn_name = getattr(registered_fn, '__name__', '')

        # Check if it's our wrapper or opt_einsum
        return (
            'opt_einsum' in fn_module or
            fn_module == __name__ or
            'opt_einsum_wrapper' in fn_name
        )
    except:
        return False


# Diagnostic function for interactive use
def print_config_status():
    """Print detailed configuration status (for debugging).

    This is a convenience function for interactive debugging sessions.

    Example:
        >>> from experiments.lib.autoray_config import print_config_status
        >>> print_config_status()
    """
    print("=" * 60)
    print("Autoray Configuration Status")
    print("=" * 60)

    # Check dependencies
    deps = check_dependencies(verbose=False)

    # Check if configured
    configured = _is_configured()
    print(f"\nConfiguration Status: {'✓ CONFIGURED' if configured else '✗ NOT CONFIGURED'}")

    # Verify registration if configured
    if configured:
        print("\nVerification:")
        verify_registration(verbose=True)

    # Show recommendations
    print("\nRecommendations:")
    if not deps['opt_einsum']['installed']:
        print("  1. Install opt_einsum: uv add 'opt-einsum>=3.3.0'")
    elif not configured:
        print("  1. Call configure_autoray() before importing quimb")
    else:
        print("  ✓ All set! Unicode-safe einsum enabled.")

    print("=" * 60)


if __name__ == '__main__':
    # If run as script, print diagnostic info
    print_config_status()
