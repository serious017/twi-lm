"""TWI: Temporal Wave Intelligence, resonator memory with input-dependent internal time."""
from .layers import PhaseAttention, TWIBlock, TWIRecurrence
from .scan import complex_diag_scan, complex_diag_scan_ref

__version__ = "0.1.0"
