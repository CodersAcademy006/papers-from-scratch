"""Array backend: CuPy when XP=cupy, else NumPy. Data crosses the boundary as NumPy; only the network runs on the device."""
import os
import numpy as onp
if os.environ.get("XP") == "cupy":
    import cupy as np
    host = np.asnumpy
else:
    np, host = onp, onp.asarray
