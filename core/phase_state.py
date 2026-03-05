"""
Phase State Management
Maintains oscillator phase continuity across audio chunks.

Zero hardcode policy: All phase behavior is registry-driven.
Fail-fast enforcement: Phase state must be explicitly provided.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class PhaseState:
    """
    Oscillator phase state for continuity across chunks.
    
    Prevents phase reset at chunk boundaries which causes echo/wa-wa artifacts.
    Phase accumulates continuously across all chunks.
    """
    phase_accumulator: float = 0.0  # Accumulated phase in radians
    sample_count: int = 0  # Total samples processed (for validation)
    
    def advance(self, freq_rad_per_sample: float) -> float:
        """
        Advance phase and return current phase value.
        
        Args:
            freq_rad_per_sample: Frequency in radians per sample
        
        Returns:
            Current phase value in radians
        """
        self.phase_accumulator += freq_rad_per_sample
        self.sample_count += 1
        return self.phase_accumulator
    
    def reset(self) -> None:
        """Reset phase accumulator (e.g., when seeking to new position)."""
        self.phase_accumulator = 0.0
        self.sample_count = 0
    
    def get_phase(self) -> float:
        """Get current phase value without advancing."""
        return self.phase_accumulator
    
    def get_sample_count(self) -> int:
        """Get total number of samples processed."""
        return self.sample_count
