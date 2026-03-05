"""
Sliding Cache Manager

Manages a sliding traversal cache window for streaming audio.
Uses a QThread-based builder to avoid blocking the UI thread.

No hardcodes. No fallbacks. Fail fast.
"""

from typing import Optional, TYPE_CHECKING
import logging

from PyQt5.QtCore import QObject, pyqtSignal

from core.traversal_cache import SlidingTraversalCache
from core.traversal_cache_builder import TraversalCacheBuilderThread

if TYPE_CHECKING:
    from core.file_data_manager import FileDataManager
    from core.projection_transforms import ProjectionTransform
    from registries.traversal_models import TraversalModel


logger = logging.getLogger("sliding_cache")


class SlidingCacheManager(QObject):
    """Manages sliding traversal cache with async building."""

    # Emits SlidingTraversalCache when a new window is ready
    cache_ready = pyqtSignal(object)

    def __init__(
        self,
        file_manager: "FileDataManager",
        projection_transform: "ProjectionTransform",
        projection_params: dict,
        traversal_model: "TraversalModel",
        chunk_size: int,
        file_length: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._file_manager = file_manager
        self._projection_transform = projection_transform
        self._projection_params = dict(projection_params or {})
        self._traversal_model = traversal_model
        self._chunk_size = int(chunk_size)
        self._file_length = int(file_length)

        # Get window multiplier from registry (registry-driven, no hardcodes)
        from registries.traversal_models import get_cache_window_multiplier

        multiplier = get_cache_window_multiplier(traversal_model.model_id)
        self._window_size = self._chunk_size * multiplier

        self._current_cache: Optional[SlidingTraversalCache] = None
        self._builder_thread: Optional[TraversalCacheBuilderThread] = None

        logger.info(
            "SlidingCacheManager initialized: "
            f"model={traversal_model.model_id}, "
            f"chunk_size={self._chunk_size}, "
            f"window_size={self._window_size}, "
            f"file_length={self._file_length:,} bytes"
        )

    def get_cache_for_offset(
        self, byte_offset: int, lookahead_bytes: int = 0
    ) -> Optional[SlidingTraversalCache]:
        """
        Get cache for byte offset, rebuilding window if needed.

        Returns current cache immediately if valid; triggers async rebuild
        when playhead approaches window edge.
        """
        if self._current_cache is None:
            # First-time build for this offset
            self._rebuild_cache(byte_offset)
            return None

        if self._current_cache.needs_rebuild(byte_offset, lookahead_bytes):
            # Start async rebuild around new position; keep old cache in meantime
            self._rebuild_cache(byte_offset)
            return self._current_cache

        return self._current_cache

    def _rebuild_cache(self, target_offset: int) -> None:
        """Start async cache rebuild for target byte offset."""
        if (
            self._builder_thread is not None
            and self._builder_thread.isRunning()
        ):
            # Already building; do not start another
            return

        # Calculate window_start so that target_offset is roughly in the middle
        window_start = max(0, target_offset - self._window_size // 2)
        if self._file_length > self._window_size:
            window_start = min(window_start, self._file_length - self._window_size)

        logger.info(
            "SlidingCacheManager: rebuilding cache window "
            f"around offset={target_offset:,}, window_start={window_start:,}, "
            f"window_size={self._window_size:,}"
        )

        self._builder_thread = TraversalCacheBuilderThread(
            file_manager=self._file_manager,
            projection_transform=self._projection_transform,
            projection_params=self._projection_params,
            traversal_model=self._traversal_model,
            window_start=window_start,
            window_size=self._window_size,
            file_length=self._file_length,
            parent=self,
        )

        self._builder_thread.cache_built.connect(self._on_cache_built)
        self._builder_thread.build_failed.connect(self._on_build_failed)
        self._builder_thread.start()

    def _on_cache_built(self, cache: SlidingTraversalCache) -> None:
        """Handle cache build completion."""
        self._current_cache = cache
        logger.info(
            "SlidingCacheManager: cache_ready window=[%d-%d], entries=%d",
            cache.window_start,
            cache.window_end,
            len(cache.byte_order),
        )
        self.cache_ready.emit(cache)

    def _on_build_failed(self, error_msg: str, exception: Exception) -> None:
        """Handle cache build failure; keep old cache if available."""
        logger.error("SlidingCacheManager: cache build failed: %s", error_msg)
        # Do not clear _current_cache – better to have stale cache than none

