"""
Streaming Audio Manager
Streaming audio playback using ring buffer and sounddevice.

Replaces chunk-based pygame.mixer.Sound approach for smooth, glitch-free playback.
"""

import logging
import threading
import numpy as np
from typing import Optional, Callable
from dataclasses import replace
from PyQt5.QtCore import QObject, pyqtSignal, QTimer

from core.audio_ring_buffer import AudioRingBuffer
from core.file_data_manager import FileDataManager
from core.audio_generation_engine import AudioConfig
from core.pcm_audio_engine import PCMAudioConfig
from core.binary_image_projection_engine import ProjectionConfig
from core.traversal_worker import TraversalWorker, TraversalWorkerControl
from registries.playback_config import get_streaming_playback_config

logger = logging.getLogger('streaming_audio')


class StreamingAudioManager(QObject):
    """
    Streaming audio playback using ring buffer and sounddevice.
    
    Uses a producer-consumer pattern:
    - Producer thread: Generates audio chunks and fills ring buffer
    - Consumer callback: Reads from ring buffer and feeds audio device
    
    This eliminates glitches, gaps, and timing issues from chunk-based playback.
    """
    
    # Signal emitted when playback position changes (byte_offset)
    position_changed = pyqtSignal(int)
    
    # Signal emitted when playback stops
    playback_finished = pyqtSignal()
    
    def __init__(
        self,
        file_manager: FileDataManager,
        audio_cfg: AudioConfig,
        projection_cfg: ProjectionConfig,
        parent=None
    ):
        super().__init__(parent)
        
        self._file_manager = file_manager
        self._audio_cfg = audio_cfg
        self._projection_cfg = projection_cfg
        
        # Get sample rate
        if not audio_cfg.use_transform_audio:
            raise ValueError("StreamingAudioManager requires use_transform_audio=True")
        
        sample_rate = audio_cfg.generator_params.get('sample_rate')
        if sample_rate is None:
            raise ValueError("sample_rate must be provided in generator_params")
        
        self._sample_rate = sample_rate
        self._data_len = file_manager.get_data_length()
        
        # Load streaming playback configuration (registry-driven)
        self._streaming_cfg = get_streaming_playback_config('default')
        
        # Extract traversal model from transform_params
        transform_params = dict(audio_cfg.transform_params or {})
        self._traversal_model_id = transform_params.pop("_traversal_model_id", None)
        self._traversal_params = transform_params.pop("_traversal_params", {})
        
        # Initialize traversal model and projection transform (if traversal enabled)
        self._traversal_model = None
        self._projection_transform = None
        if self._traversal_model_id:
            try:
                from registries.traversal_models import get_traversal_model
                from core.projection_transforms import PROJECTION_TRANSFORMS
                
                self._traversal_model = get_traversal_model(self._traversal_model_id)
                self._projection_transform = PROJECTION_TRANSFORMS[
                    projection_cfg.projection_type
                ]
                logger.info(
                    f"StreamingAudioManager: traversal enabled "
                    f"(model={self._traversal_model_id}, projection={projection_cfg.projection_type})"
                )
            except Exception as e:  # noqa: BLE001
                logger.error(
                    f"Failed to initialize traversal model '{self._traversal_model_id}': {e}",
                    exc_info=True,
                )
                raise
        
        # Create base PCM config (traversal_cache provided per-chunk by worker)
        self._pcm_cfg_base = PCMAudioConfig(
            sample_rate=sample_rate,
            transform_params=transform_params,
            projection_type=projection_cfg.projection_type,
            projection_params=projection_cfg.projection_params or {},
            chunk_size=12288,  # Base chunk size (worker uses registry-driven pcm_chunk_blocks)
            traversal_model_id=self._traversal_model_id,
            traversal_cache=None,
        )
        
        # Ring buffer: registry-driven size (power-of-2 samples for efficiency)
        buffer_size_samples = int(self._streaming_cfg.ringbuffer_seconds * sample_rate)
        # Round up to next power of 2 (AudioRingBuffer does this, but we log it)
        actual_buffer_size = 1
        while actual_buffer_size < buffer_size_samples:
            actual_buffer_size <<= 1
        self._ring_buffer = AudioRingBuffer(actual_buffer_size, channels=1, dtype=np.int16)
        
        # Traversal worker control (thread-safe communication)
        self._worker_control = TraversalWorkerControl()
        
        # Traversal worker (pure Python thread, no QObject)
        self._traversal_worker: Optional[TraversalWorker] = None
        
        # Playback state
        self._is_playing = False
        self._is_paused = False
        self._current_byte_offset = 0
        self._current_sample_index = 0
        self._stream = None
        
        # Underflow tracking
        self._underflow_count = 0
        
        # Worker health monitoring
        self._worker_health_timer = QTimer(self)
        self._worker_health_timer.timeout.connect(self._check_worker_health)
        self._worker_health_timer.setInterval(1000)  # Check every second
        
        # Position tracking
        self._position_timer = QTimer(self)
        self._position_timer.timeout.connect(self._update_position)
        self._position_timer.setInterval(50)  # Update every 50ms (registry-driven via playhead_update_threshold_ms)
        
        # Initialize sounddevice
        self._sounddevice_available = False
        self._sd = None
        try:
            import sounddevice as sd_lib

            self._sd = sd_lib
            # Just mark as available if import succeeds
            # We'll test actual functionality when trying to use it
            self._sounddevice_available = True
            logger.info(
                f"StreamingAudioManager initialized: sample_rate={sample_rate}, "
                f"buffer_size={actual_buffer_size} samples ({self._streaming_cfg.ringbuffer_seconds:.2f}s), "
                f"prebuffer={self._streaming_cfg.prebuffer_seconds:.2f}s, "
                f"audio_blocksize={self._streaming_cfg.audio_blocksize}, "
                f"pcm_chunk_blocks={self._streaming_cfg.pcm_chunk_blocks}, "
                f"sounddevice imported successfully"
            )
        except ImportError as import_e:  # pragma: no cover - environment specific
            logger.error(
                "sounddevice not available (ImportError: %s). "
                "Install with: pip install sounddevice",
                import_e,
            )
            self._sounddevice_available = False
            self._sd = None
        except Exception as e:  # noqa: BLE001
            logger.error("Failed to initialize sounddevice: %s", e, exc_info=True)
            self._sounddevice_available = False
            self._sd = None
    
    def play_from_offset(self, byte_offset: int) -> None:
        """
        Start streaming from specified byte offset.
        
        Args:
            byte_offset: Byte position to start from (0 to len(data)-1)
        """
        if not self._sounddevice_available or self._sd is None:
            raise ValueError("sounddevice not available. Install with: pip install sounddevice")
        
        # Validate and clamp byte_offset
        if byte_offset < 0:
            logger.warning(f"byte_offset {byte_offset} < 0, clamping to 0")
            byte_offset = 0
        elif byte_offset >= self._data_len:
            logger.warning(f"byte_offset {byte_offset} >= data_len {self._data_len}, clamping")
            byte_offset = max(0, self._data_len - 1)
        
        logger.debug(f"play_from_offset: byte_offset={byte_offset}, data_len={self._data_len}")
        
        # Stop any existing playback
        self.pause()
        
        # Reset state
        self._ring_buffer.reset()
        self._current_byte_offset = byte_offset
        self._current_sample_index = byte_offset
        self._underflow_count = 0
        
        # Create/restart traversal worker
        if self._traversal_worker is None or not self._traversal_worker.is_alive():
            if self._traversal_model is None or self._projection_transform is None:
                # Sequential playback (no traversal)
                raise ValueError("Traversal model and projection transform required for transform audio")
            
            self._worker_control = TraversalWorkerControl()
            self._traversal_worker = TraversalWorker(
                file_manager=self._file_manager,
                streaming_cfg=self._streaming_cfg,
                projection_transform=self._projection_transform,
                projection_params=self._projection_cfg.projection_params or {},
                traversal_model=self._traversal_model,
                traversal_params=self._traversal_params,
                ring_buffer=self._ring_buffer,
                control=self._worker_control,
                sample_rate=self._sample_rate,
                pcm_cfg_base=self._pcm_cfg_base,
                file_length=self._data_len,
            )
            self._traversal_worker.start()
            logger.info("TraversalWorker started")
        
        # Set play offset in worker control
        with self._worker_control.lock:
            self._worker_control.play_offset = byte_offset
            self._worker_control.pause_flag = False
            self._worker_control.stop_flag = False
        
        # Prebuffer: wait until ring buffer has enough samples
        prebuffer_samples = int(self._streaming_cfg.prebuffer_seconds * self._sample_rate)
        logger.info(f"Prebuffering: waiting for {prebuffer_samples} samples ({self._streaming_cfg.prebuffer_seconds:.2f}s)")
        
        import time
        start_time = time.time()
        timeout = 10.0  # Max 10 seconds for prebuffering
        while self._ring_buffer.available_read() < prebuffer_samples:
            if time.time() - start_time > timeout:
                logger.warning(f"Prebuffering timeout after {timeout}s")
                break
            time.sleep(0.01)  # Check every 10ms
        
        prebuffer_actual = self._ring_buffer.available_read()
        logger.info(f"Prebuffering complete: {prebuffer_actual} samples ({prebuffer_actual / self._sample_rate:.2f}s)")
        
        # Start audio stream
        try:
            self._stream = self._sd.OutputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype=np.int16,
                callback=self._audio_callback,
                blocksize=self._streaming_cfg.audio_blocksize,
                latency='low'
            )
            self._stream.start()
            self._is_playing = True
            self._is_paused = False
            self._position_timer.start()
            self._worker_health_timer.start()  # Start monitoring worker health
            logger.info(f"Streaming started from byte_offset={byte_offset}")
        except Exception as e:
            logger.error(f"Failed to start audio stream: {e}", exc_info=True)
            with self._worker_control.lock:
                self._worker_control.stop_flag = True
            self._sounddevice_available = False
            raise ValueError(f"Failed to start audio stream: {e}") from e
    
    def pause(self) -> None:
        """Pause streaming."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream = None
            except Exception as e:
                logger.debug(f"Error stopping stream: {e}")
        
        # Pause worker (don't stop it - allows resume)
        if self._worker_control is not None:
            with self._worker_control.lock:
                self._worker_control.pause_flag = True
        
        self._is_playing = False
        self._is_paused = True
        self._position_timer.stop()
        self._worker_health_timer.stop()
        logger.debug("Streaming paused")
    
    def resume(self) -> None:
        """Resume streaming from current position."""
        if not self._is_paused:
            return
        
        if not self._sounddevice_available or self._sd is None:
            raise ValueError("sounddevice not available")
        
        # Resume worker
        if self._worker_control is not None:
            with self._worker_control.lock:
                self._worker_control.pause_flag = False
        
        # Restart audio stream
        try:
            self._stream = self._sd.OutputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype=np.int16,
                callback=self._audio_callback,
                blocksize=self._streaming_cfg.audio_blocksize,
                latency='low'
            )
            self._stream.start()
            self._is_playing = True
            self._is_paused = False
            self._position_timer.start()
            self._worker_health_timer.start()  # Resume monitoring
            logger.info("Streaming resumed")
        except Exception as e:
            logger.error(f"Failed to resume audio stream: {e}", exc_info=True)
            raise ValueError(f"Failed to resume audio stream: {e}") from e
    
    def seek_to_offset(self, byte_offset: int) -> None:
        """
        Seek to new position.
        
        Args:
            byte_offset: Byte position to seek to
        """
        was_playing = self._is_playing
        
        self.pause()
        
        # Validate and clamp
        if byte_offset < 0:
            byte_offset = 0
        elif byte_offset >= self._data_len:
            byte_offset = max(0, self._data_len - 1)
        
        # Reset ring buffer and update worker control
        self._ring_buffer.reset()
        self._current_byte_offset = byte_offset
        self._current_sample_index = byte_offset
        self._underflow_count = 0
        
        if self._worker_control is not None:
            with self._worker_control.lock:
                self._worker_control.seek_offset = byte_offset
                self._worker_control.play_offset = byte_offset
        
        logger.debug(f"seek_to_offset: Seeking to byte_offset={byte_offset}")
        
        if was_playing:
            self.play_from_offset(byte_offset)
    
    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        """
        Audio callback - called by sounddevice to get audio data.
        
        Ultra-lightweight: only reads from ring buffer and writes to device.
        All heavy computation (traversal, projection, audio generation) runs in TraversalWorker.
        """
        if status:
            logger.warning(f"Audio callback status: {status}")
        
        # Read from ring buffer (always returns 2D: frames, channels)
        samples = self._ring_buffer.read(frames)
        
        # Track underflows (when buffer doesn't have enough samples)
        if samples.shape[0] < frames:
            self._underflow_count += 1
            available = self._ring_buffer.available_read()
            logger.warning(
                f"Audio underflow #{self._underflow_count}: requested {frames} frames, "
                f"got {samples.shape[0]}, buffer has {available} samples available. "
                f"Max allowed: {self._streaming_cfg.max_underflows_before_stop}"
            )
            if self._underflow_count >= self._streaming_cfg.max_underflows_before_stop:
                logger.error(
                    f"Too many underflows ({self._underflow_count}), stopping playback. "
                    f"Max allowed: {self._streaming_cfg.max_underflows_before_stop}"
                )
                # Stop playback
                self.pause()
                self.playback_finished.emit()
                return
        
        # Dynamically detect outdata shape (no hardcode)
        outdata_ndim = outdata.ndim
        outdata_shape = outdata.shape
        
        try:
            if samples.ndim == 2:
                # Ring buffer always returns 2D (frames, channels)
                # Handle frame count mismatch
                if samples.shape[0] != frames:
                    # Wrong number of samples - pad or truncate
                    if samples.shape[0] < frames:
                        # Pad with zeros
                        padded = np.zeros((frames, samples.shape[1]), dtype=samples.dtype)
                        padded[:samples.shape[0]] = samples
                        samples = padded
                    else:
                        # Truncate
                        samples = samples[:frames]
                
                # Extract mono channel (first channel)
                mono = samples[:, 0]  # 1D: (frames,)
                
                # Ensure correct dtype
                if mono.dtype != outdata.dtype:
                    mono = mono.astype(outdata.dtype)
                
                # Dynamically match outdata shape
                if outdata_ndim == 1:
                    # outdata is 1D: (frames,)
                    outdata[:] = mono
                elif outdata_ndim == 2:
                    # outdata is 2D: (frames, channels) or (frames, 1)
                    if outdata_shape[1] == 1:
                        # outdata is (frames, 1) - reshape mono to 2D
                        outdata[:] = mono.reshape(-1, 1)
                    else:
                        # outdata is (frames, channels) - broadcast first channel
                        outdata[:, 0] = mono
                        # Zero out other channels if any
                        if outdata_shape[1] > 1:
                            outdata[:, 1:] = 0
                else:
                    raise ValueError(
                        f"Unexpected outdata.ndim: {outdata_ndim}, "
                        f"expected 1 or 2. outdata.shape={outdata_shape}"
                    )
            else:
                # samples is 1D (shouldn't happen - ring buffer always returns 2D)
                # But handle it dynamically for robustness
                if len(samples) != frames:
                    # Pad or truncate
                    if len(samples) < frames:
                        padded = np.zeros(frames, dtype=samples.dtype)
                        padded[:len(samples)] = samples
                        samples = padded
                    else:
                        samples = samples[:frames]
                
                # Ensure correct dtype
                if samples.dtype != outdata.dtype:
                    samples = samples.astype(outdata.dtype)
                
                # Dynamically match outdata shape
                if outdata_ndim == 1:
                    outdata[:] = samples
                elif outdata_ndim == 2:
                    outdata[:, 0] = samples
                    if outdata_shape[1] > 1:
                        outdata[:, 1:] = 0
                else:
                    raise ValueError(
                        f"Unexpected outdata.ndim: {outdata_ndim}, "
                        f"expected 1 or 2. outdata.shape={outdata_shape}"
                    )
        except Exception as e:
            logger.error(
                f"Error in audio callback: {e}, "
                f"samples.shape={samples.shape if hasattr(samples, 'shape') else 'N/A'}, "
                f"outdata.shape={outdata.shape}, outdata.ndim={outdata.ndim}, frames={frames}",
                exc_info=True
            )
            # Fill with silence on error
            outdata[:] = 0
        
        # Update position based on samples read
        self._current_sample_index += frames
    
    def _update_position(self) -> None:
        """Update playback position and emit signal."""
        if not self._is_playing:
            return
        
        # Get current byte offset from worker (if available)
        if self._traversal_worker is not None:
            worker_offset = self._traversal_worker.get_current_byte_offset()
            if worker_offset > 0:
                self._current_byte_offset = worker_offset
        
        # Fallback to sample-based calculation
        byte_offset = min(self._current_byte_offset, self._data_len - 1)
        
        self.position_changed.emit(byte_offset)
        
        # Check if finished (worker will signal via playback_finished when buffer drains)
        if self._current_byte_offset >= self._data_len:
            self.pause()
            self.playback_finished.emit()
    
    def get_current_byte_offset(self) -> int:
        """Get current playback position as byte offset."""
        return self._current_byte_offset
    
    def is_playing(self) -> bool:
        """Check if audio is currently playing."""
        return self._is_playing and self._stream is not None
    
    def get_duration_samples(self) -> int:
        """Get total number of samples (approximate, based on data length)."""
        return self._data_len  # 1:1 mapping for transform audio
    
    def get_duration_bytes(self) -> int:
        """Get total data length in bytes."""
        return self._data_len
    
    def close(self) -> None:
        """Close and cleanup resources."""
        self.pause()
        
        # Stop worker
        if self._worker_control is not None:
            with self._worker_control.lock:
                self._worker_control.stop_flag = True
        
        if self._traversal_worker is not None and self._traversal_worker.is_alive():
            self._traversal_worker.join(timeout=2.0)
        
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        
        logger.info("StreamingAudioManager closed")
    
    def _check_worker_health(self) -> None:
        """Monitor worker thread health and detect crashes."""
        if not self._is_playing:
            return
        
        if self._traversal_worker is None:
            logger.error("Worker health check: TraversalWorker is None but playback is active!")
            self.pause()
            self.playback_finished.emit()
            return
        
        if not self._traversal_worker.is_alive():
            logger.error(
                "Worker health check: TraversalWorker thread is DEAD! "
                f"Ring buffer has {self._ring_buffer.available_read()} samples available. "
                "Playback will stop."
            )
            self.pause()
            self.playback_finished.emit()
            return
        
        # Check if worker is stuck (no progress and buffer is draining)
        if self._worker_control is not None:
            with self._worker_control.lock:
                worker_offset = self._traversal_worker.get_current_byte_offset()
                buffer_available = self._ring_buffer.available_read()
                
                # If buffer is very low and worker hasn't advanced, it might be stuck
                low_watermark_samples = int(self._streaming_cfg.low_watermark_seconds * self._sample_rate)
                if buffer_available < low_watermark_samples:
                    logger.warning(
                        f"Worker health check: Buffer critically low ({buffer_available} samples, "
                        f"{buffer_available / self._sample_rate:.2f}s) "
                        f"and worker at offset {worker_offset:,}. Worker may be stuck or crashed."
                    )
