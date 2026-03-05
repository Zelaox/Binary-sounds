"""
File Data Manager
Abstract interface for file data access.
Supports memory-mapped and in-memory strategies.
No hardcodes. No fallbacks. Fail fast.
"""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class FileDataManager(ABC):
    """Abstract interface for file data access."""
    
    @abstractmethod
    def get_data_slice(self, offset: int, size: int) -> bytes:
        """
        Get a slice of data from the file.
        
        Args:
            offset: Byte offset in file
            size: Number of bytes to read
        
        Returns:
            bytes: Data slice
        
        Raises:
            ValueError: If offset < 0 or size < 0
            IndexError: If offset + size exceeds file size
        """
        pass
    
    @abstractmethod
    def get_data_length(self) -> int:
        """
        Get total file size in bytes.
        
        Returns:
            int: File size in bytes
        """
        pass
    
    @abstractmethod
    def close(self) -> None:
        """Close file and release resources."""
        pass
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


class MemoryMappedFileManager(FileDataManager):
    """Memory-mapped file access using np.memmap."""
    
    def __init__(self, file_path: str, params: dict):
        """
        Initialize memory-mapped file manager.
        
        Args:
            file_path: Path to file
            params: Must contain 'mode' and 'dtype' keys
        
        Raises:
            KeyError: If required params missing
            ValueError: If file_path invalid
        """
        if not file_path:
            raise ValueError("file_path must be non-empty")
        
        mode = params.get('mode')
        dtype_str = params.get('dtype')
        
        if mode is None:
            raise KeyError("params must contain 'mode' key")
        if dtype_str is None:
            raise KeyError("params must contain 'dtype' key")
        
        # Convert dtype string to numpy dtype
        dtype_map = {
            'uint8': np.uint8,
            'uint16': np.uint16,
            'uint32': np.uint32,
        }
        if dtype_str not in dtype_map:
            raise ValueError(f"Unsupported dtype '{dtype_str}'. Supported: {list(dtype_map.keys())}")
        
        self._file_path = file_path
        self._mode = mode
        self._dtype = dtype_map[dtype_str]
        
        # Create memory-mapped array
        try:
            self._mmap = np.memmap(file_path, dtype=self._dtype, mode=mode)
        except Exception as e:
            raise ValueError(f"Failed to create memory map for '{file_path}': {e}")
    
    def get_data_slice(self, offset: int, size: int) -> bytes:
        """Get slice from memory-mapped file."""
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")
        if size < 0:
            raise ValueError(f"size must be >= 0, got {size}")
        
        file_size = len(self._mmap)
        if offset >= file_size:
            raise IndexError(f"offset {offset} >= file_size {file_size}")
        
        # Clamp size to available data
        available = file_size - offset
        size = min(size, available)
        
        if size == 0:
            return b''
        
        # Get slice from memory map
        slice_data = self._mmap[offset:offset + size]
        
        # Convert to bytes
        if self._dtype == np.uint8:
            return slice_data.tobytes()
        else:
            # For other dtypes, convert to uint8 bytes
            return slice_data.astype(np.uint8).tobytes()
    
    def get_data_length(self) -> int:
        """Get file size from memory map."""
        return len(self._mmap)
    
    def close(self) -> None:
        """Close memory map (cleanup handled by numpy)."""
        self._mmap = None


class BytesFileManager(FileDataManager):
    """In-memory bytes access."""
    
    def __init__(self, params: dict):
        """
        Initialize bytes file manager.
        
        Args:
            params: Must contain 'data' key with bytes
        
        Raises:
            KeyError: If 'data' key missing
            TypeError: If data is not bytes
        """
        if 'data' not in params:
            raise KeyError("params must contain 'data' key")
        
        data = params['data']
        if not isinstance(data, bytes):
            raise TypeError(f"data must be bytes, got {type(data)}")
        
        self._data = data
    
    def get_data_slice(self, offset: int, size: int) -> bytes:
        """Get slice from in-memory bytes."""
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")
        if size < 0:
            raise ValueError(f"size must be >= 0, got {size}")
        
        file_size = len(self._data)
        if offset >= file_size:
            raise IndexError(f"offset {offset} >= file_size {file_size}")
        
        # Clamp size to available data
        available = file_size - offset
        size = min(size, available)
        
        if size == 0:
            return b''
        
        return self._data[offset:offset + size]
    
    def get_data_length(self) -> int:
        """Get data length."""
        return len(self._data)
    
    def close(self) -> None:
        """Close bytes manager (no-op for in-memory)."""
        pass
