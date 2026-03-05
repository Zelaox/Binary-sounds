"""
Traversal Cache Builder (QThread)

Builds sliding traversal cache windows asynchronously on a background
Qt thread so that the main UI thread never blocks.

No hardcodes. No fallbacks. Fail fast.
"""

from typing import TYPE_CHECKING
import logging
import time

from PyQt5.QtCore import QThread, pyqtSignal

from core.file_data_manager import FileDataManager
from core.projection_transforms import ProjectionTransform

if TYPE_CHECKING:
    from registries.traversal_models import TraversalModel
    from core.traversal_cache import SlidingTraversalCache


logger = logging.getLogger("traversal_cache_builder")


class TraversalCacheBuilderThread(QThread):
    """
    QThread for building a sliding traversal cache window asynchronously.

    Emits:
        cache_built(SlidingTraversalCache)
        build_failed(str, Exception)
        build_progress(int, int)  # (current, total) – reserved for future use
    """

    cache_built = pyqtSignal(object)
    build_failed = pyqtSignal(str, object)
    build_progress = pyqtSignal(int, int)

    def __init__(
        self,
        file_manager: FileDataManager,
        projection_transform: ProjectionTransform,
        projection_params: dict,
        traversal_model: "TraversalModel",
        window_start: int,
        window_size: int,
        file_length: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._file_manager = file_manager
        self._projection_transform = projection_transform
        self._projection_params = projection_params
        self._traversal_model = traversal_model
        self._window_start = int(window_start)
        self._window_size = int(window_size)
        self._file_length = int(file_length)

    def run(self) -> None:
        """Build cache in background thread."""
        start_time = time.time()
        try:
            from core.traversal_cache import build_sliding_traversal_cache

            cache = build_sliding_traversal_cache(
                file_manager=self._file_manager,
                projection_transform=self._projection_transform,
                projection_params=self._projection_params,
                traversal_model=self._traversal_model,
                window_start=self._window_start,
                window_size=self._window_size,
                file_length=self._file_length,
            )

            build_time = time.time() - start_time
            logger.info(
                "Traversal cache build completed: "
                f"window=[{cache.window_start:,}-{cache.window_end:,}], "
                f"entries={len(cache.byte_order):,}, "
                f"time={build_time:.3f}s"
            )

            self.cache_built.emit(cache)
        except Exception as exc:  # noqa: BLE001
            build_time = time.time() - start_time
            error_msg = (
                f"Traversal cache build failed after {build_time:.3f}s: {exc}"
            )
            logger.error(error_msg, exc_info=True)
            self.build_failed.emit(error_msg, exc)

