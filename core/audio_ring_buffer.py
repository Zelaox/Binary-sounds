"""
Audio Ring Buffer
Thread-safe ring buffer for streaming audio playback.

Producer: Audio generation thread fills buffer
Consumer: Audio callback reads from buffer
"""

import threading
import numpy as np
from typing import Optional


class AudioRingBuffer:
    """
    Thread-safe ring buffer for streaming audio.
    
    Uses a circular buffer to decouple audio generation (producer)
    from audio playback (consumer), preventing underruns and glitches.
    """
    
    def __init__(self, size_samples: int, channels: int = 1, dtype=np.int16):
        """
        Initialize ring buffer.
        
        Args:
            size_samples: Buffer size in samples (must be power of 2 for efficiency)
            channels: Number of audio channels (1 = mono, 2 = stereo)
            dtype: Sample data type (default: int16)
        """
        if size_samples <= 0:
            raise ValueError(f"size_samples must be > 0, got {size_samples}")
        if channels <= 0:
            raise ValueError(f"channels must be > 0, got {channels}")
        
        # Round up to next power of 2 for efficient modulo operations
        actual_size = 1
        while actual_size < size_samples:
            actual_size <<= 1
        
        self.buffer = np.zeros((actual_size, channels), dtype=dtype)
        self.size = actual_size
        self.channels = channels
        self.dtype = dtype
        
        # Position tracking (thread-safe with lock)
        self.write_pos = 0
        self.read_pos = 0
        self.lock = threading.Lock()
        
        # Statistics
        self.total_written = 0
        self.total_read = 0
        self.underruns = 0  # Count of read attempts when buffer was empty
    
    def write(self, samples: np.ndarray) -> int:
        """
        Write samples to buffer.
        
        Args:
            samples: Audio samples, shape (n_samples, channels) or (n_samples,) for mono
        
        Returns:
            Number of samples actually written (may be less if buffer is full)
        """
        if samples.size == 0:
            return 0
        
        # Ensure correct shape
        if samples.ndim == 1:
            # Mono input - reshape to (n_samples, 1)
            samples = samples.reshape(-1, 1)
        elif samples.ndim == 2:
            # Already 2D
            if samples.shape[1] != self.channels:
                raise ValueError(
                    f"Sample channels mismatch: buffer has {self.channels}, "
                    f"got {samples.shape[1]}"
                )
        else:
            raise ValueError(f"Invalid sample shape: {samples.ndim}D, expected 1D or 2D")
        
        num_samples = samples.shape[0]
        
        with self.lock:
            available = self.available_write_locked()
            if available == 0:
                # Buffer full - can't write
                return 0
            
            # Write as much as possible
            write_count = min(num_samples, available)
            
            # Handle wrap-around
            end_pos = self.write_pos + write_count
            if end_pos <= self.size:
                # No wrap-around
                self.buffer[self.write_pos:end_pos] = samples[:write_count]
            else:
                # Wrap-around: write to end, then from start
                first_part = self.size - self.write_pos
                self.buffer[self.write_pos:] = samples[:first_part]
                second_part = write_count - first_part
                self.buffer[:second_part] = samples[first_part:write_count]
            
            self.write_pos = (self.write_pos + write_count) % self.size
            self.total_written += write_count
        
        return write_count
    
    def read(self, num_samples: int) -> np.ndarray:
        """
        Read samples from buffer.
        
        Args:
            num_samples: Number of samples to read
        
        Returns:
            Audio samples, shape (num_samples, channels)
            If buffer is empty, returns zeros (silence)
        """
        if num_samples <= 0:
            return np.zeros((0, self.channels), dtype=self.dtype)
        
        with self.lock:
            available = self.available_read_locked()
            if available == 0:
                # Buffer empty - return silence (underrun)
                self.underruns += 1
                return np.zeros((num_samples, self.channels), dtype=self.dtype)
            
            # Read as much as available (may be less than requested)
            read_count = min(num_samples, available)
            
            # Allocate output buffer
            output = np.zeros((read_count, self.channels), dtype=self.dtype)
            
            # Handle wrap-around
            end_pos = self.read_pos + read_count
            if end_pos <= self.size:
                # No wrap-around
                output[:] = self.buffer[self.read_pos:end_pos]
            else:
                # Wrap-around: read to end, then from start
                first_part = self.size - self.read_pos
                output[:first_part] = self.buffer[self.read_pos:]
                second_part = read_count - first_part
                output[first_part:] = self.buffer[:second_part]
            
            self.read_pos = (self.read_pos + read_count) % self.size
            self.total_read += read_count
        
        # If we read less than requested, pad with zeros
        if read_count < num_samples:
            padding = np.zeros((num_samples - read_count, self.channels), dtype=self.dtype)
            output = np.concatenate([output, padding], axis=0)
        
        return output
    
    def available_read(self) -> int:
        """Get number of samples available to read (thread-safe)."""
        with self.lock:
            return self.available_read_locked()
    
    def available_read_locked(self) -> int:
        """Get number of samples available to read (must hold lock)."""
        if self.write_pos >= self.read_pos:
            return self.write_pos - self.read_pos
        else:
            # Wrap-around
            return (self.size - self.read_pos) + self.write_pos
    
    def available_write(self) -> int:
        """Get number of samples available to write (thread-safe)."""
        with self.lock:
            return self.available_write_locked()
    
    def available_write_locked(self) -> int:
        """Get number of samples available to write (must hold lock)."""
        # Leave one sample gap to distinguish full from empty
        if self.write_pos >= self.read_pos:
            return (self.size - self.write_pos) + self.read_pos - 1
        else:
            return self.read_pos - self.write_pos - 1
    
    def reset(self) -> None:
        """Reset buffer (clear all data)."""
        with self.lock:
            self.write_pos = 0
            self.read_pos = 0
            self.buffer.fill(0)
            self.total_written = 0
            self.total_read = 0
            self.underruns = 0
    
    def get_statistics(self) -> dict:
        """Get buffer statistics."""
        with self.lock:
            return {
                'size': self.size,
                'channels': self.channels,
                'available_read': self.available_read_locked(),
                'available_write': self.available_write_locked(),
                'total_written': self.total_written,
                'total_read': self.total_read,
                'underruns': self.underruns,
                'fill_percent': (self.available_read_locked() / self.size) * 100.0
            }
