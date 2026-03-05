"""
Traversal Worker Thread
Pure Python thread (no QObject) that builds traversal windows and generates PCM audio.

Decouples heavy computation (projection, traversal, audio generation) from
real-time audio callback, preventing underruns and glitches.

No hardcodes. No fallbacks. Fail fast.
"""

import logging
import threading
import time
from dataclasses import dataclass, replace
from typing import Optional
import numpy as np

from core.file_data_manager import FileDataManager
from core.projection_transforms import ProjectionTransform
from core.audio_ring_buffer import AudioRingBuffer
from core.pcm_audio_engine import PCMAudioConfig, generate_pcm_audio
from core.phase_state import PhaseState
from core.traversal_cache import build_window_for_offset, SlidingTraversalCache
from registries.playback_config import StreamingPlaybackConfig
from registries.traversal_models import TraversalModel

logger = logging.getLogger('traversal_worker')
if not logger.handlers:
    from pathlib import Path
    from datetime import datetime
    
    logs_dir = Path('logs')
    logs_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = logs_dir / f'traversal_worker_{timestamp}.log'
    
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    file_handler.setLevel(logging.DEBUG)
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(
        '[WORKER] %(asctime)s.%(msecs)03d %(levelname)s: %(message)s',
        datefmt='%H:%M:%S'
    ))
    console_handler.setLevel(logging.INFO)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.setLevel(logging.DEBUG)
    logger.info(f"Traversal worker logging initialized: {log_file}")


@dataclass
class TraversalWorkerControl:
    """
    Thread-safe control structure for TraversalWorker.
    
    All fields are accessed with locks where necessary.
    """
    play_offset: int = 0
    seek_offset: Optional[int] = None
    stop_flag: bool = False
    pause_flag: bool = False
    lock: threading.Lock = None
    
    def __post_init__(self):
        if self.lock is None:
            self.lock = threading.Lock()


class TraversalWorker(threading.Thread):
    """
    Worker thread that builds traversal windows and generates PCM audio.
    
    Pure Python thread (no QObject) to avoid Qt thread parenting issues.
    All heavy operations (projection, traversal, audio generation) run here.
    """
    
    def __init__(
        self,
        file_manager: FileDataManager,
        streaming_cfg: StreamingPlaybackConfig,
        projection_transform: ProjectionTransform,
        projection_params: dict,
        traversal_model: TraversalModel,
        traversal_params: dict,
        ring_buffer: AudioRingBuffer,
        control: TraversalWorkerControl,
        sample_rate: int,
        pcm_cfg_base: PCMAudioConfig,
        file_length: int,
        daemon: bool = True,
    ):
        """
        Initialize traversal worker.
        
        Args:
            file_manager: FileDataManager instance
            streaming_cfg: Streaming playback configuration (registry-driven)
            projection_transform: Projection transform to use
            projection_params: Projection parameters
            traversal_model: Traversal model to apply
            traversal_params: Traversal-specific parameters
            ring_buffer: AudioRingBuffer to write PCM samples to
            control: TraversalWorkerControl for thread-safe communication
            sample_rate: Audio sample rate
            pcm_cfg_base: Base PCMAudioConfig (will be modified per-chunk)
            file_length: Total file length in bytes
            daemon: Whether thread is daemon (default: True)
        """
        super().__init__(daemon=daemon, name='TraversalWorker')
        
        self._file_manager = file_manager
        self._streaming_cfg = streaming_cfg
        self._projection_transform = projection_transform
        self._projection_params = projection_params
        self._traversal_model = traversal_model
        self._traversal_params = traversal_params
        self._ring_buffer = ring_buffer
        self._control = control
        self._sample_rate = sample_rate
        self._pcm_cfg_base = pcm_cfg_base
        self._file_length = file_length
        
        # Compute derived parameters (registry-driven)
        self._bytes_per_pcm_chunk = streaming_cfg.audio_blocksize * streaming_cfg.pcm_chunk_blocks
        self._low_watermark_samples = int(streaming_cfg.low_watermark_seconds * sample_rate)
        self._target_watermark_samples = int(streaming_cfg.target_watermark_seconds * sample_rate)
        self._high_watermark_samples = int(streaming_cfg.high_watermark_seconds * sample_rate)
        
        # Compute window size dynamically from registry (no hardcodes)
        # Formula: window_size = base_chunk_bytes × multiplier
        # Window will be clamped to [min_window_bytes, max_window_bytes] in build_window_for_offset()
        from registries.traversal_models import get_cache_window_multiplier
        
        base_chunk_bytes = streaming_cfg.traversal_base_chunk_bytes
        multiplier = get_cache_window_multiplier(traversal_model.model_id)
        self._window_size = base_chunk_bytes * multiplier
        
        logger.info(
            f"TraversalWorker window size calculation: "
            f"base_chunk_bytes={base_chunk_bytes:,} (from registry) × "
            f"multiplier={multiplier} (from {traversal_model.model_id}) = "
            f"{self._window_size:,} bytes (will be clamped to "
            f"[{streaming_cfg.traversal_min_window_bytes:,}, "
            f"{streaming_cfg.traversal_max_window_bytes:,}])"
        )
        
        # State
        self._current_byte_offset = 0
        self._current_cache: Optional[SlidingTraversalCache] = None
        self._phase_state: Optional[PhaseState] = None
        
        logger.info(
            f"TraversalWorker initialized: "
            f"window_size={self._window_size:,} bytes, "
            f"bytes_per_pcm_chunk={self._bytes_per_pcm_chunk:,}, "
            f"watermarks=[{self._low_watermark_samples}, {self._target_watermark_samples}, {self._high_watermark_samples}] samples"
        )
    
    def run(self) -> None:
        """Main worker loop: build traversal windows and generate PCM audio."""
        logger.info(
            f"TraversalWorker started: file_length={self._file_length:,} bytes, "
            f"window_size={self._window_size:,} bytes, "
            f"bytes_per_pcm_chunk={self._bytes_per_pcm_chunk:,}, "
            f"traversal_model={self._traversal_model.model_id if self._traversal_model else 'None'}"
        )
        
        try:
            while not self._control.stop_flag:
                with self._control.lock:
                    if self._control.pause_flag:
                        time.sleep(0.01)
                        continue
                    
                    # Handle seek
                    if self._control.seek_offset is not None:
                        self._current_byte_offset = self._control.seek_offset
                        self._control.seek_offset = None
                        # Reset phase on seek
                        if self._phase_state is not None:
                            self._phase_state.reset()
                        # Invalidate cache (will rebuild on next iteration)
                        self._current_cache = None
                        logger.debug(f"Worker: Seek to offset {self._current_byte_offset:,}")
                    
                    # Update play offset
                    if self._control.play_offset != self._current_byte_offset:
                        self._current_byte_offset = self._control.play_offset
                        # Invalidate cache if offset changed significantly
                        if self._current_cache is not None:
                            if self._current_cache.needs_rebuild(
                                self._current_byte_offset,
                                lookahead_bytes=self._bytes_per_pcm_chunk
                            ):
                                self._current_cache = None
                
                # Check if we've reached the end
                if self._current_byte_offset >= self._file_length:
                    logger.debug("Worker: Reached end of file")
                    break
                
                # Check ring buffer watermarks (triple watermark system)
                available = self._ring_buffer.available_read()
                available_seconds = available / self._sample_rate
                
                if available >= self._high_watermark_samples:
                    # Plenty of audio buffered – let device consume
                    time.sleep(0.01)
                    continue
                
                if available >= self._target_watermark_samples:
                    # Between TARGET and HIGH – short sleep to smooth CPU usage
                    time.sleep(0.002)
                
                # Log when buffer is below low watermark (critical)
                if available < self._low_watermark_samples:
                    logger.warning(
                        f"Worker: Buffer below low watermark: {available} samples "
                        f"({available_seconds:.2f}s) < {self._low_watermark_samples} "
                        f"({self._streaming_cfg.low_watermark_seconds:.2f}s). "
                        f"Generating audio urgently."
                    )
                
                # Below TARGET (and especially below LOW) – generate more audio
                # Build/rebuild traversal cache window if needed
                if (
                    self._current_cache is None
                    or self._current_cache.needs_rebuild(
                        self._current_byte_offset,
                        lookahead_bytes=self._bytes_per_pcm_chunk
                    )
                ):
                    try:
                        import time
                        build_start = time.time()
                        logger.info(
                            f"Worker: Building traversal cache window for offset {self._current_byte_offset:,} "
                            f"(window_size={self._window_size:,} bytes, "
                            f"file_length={self._file_length:,} bytes)"
                        )
                        self._current_cache = build_window_for_offset(
                            file_manager=self._file_manager,
                            projection_transform=self._projection_transform,
                            projection_params=self._projection_params,
                            traversal_model=self._traversal_model,
                            target_offset=self._current_byte_offset,
                            window_size=self._window_size,
                            file_length=self._file_length,
                            min_window_bytes=self._streaming_cfg.traversal_min_window_bytes,
                            max_window_bytes=self._streaming_cfg.traversal_max_window_bytes,
                        )
                        build_time = time.time() - build_start
                        window_bytes = self._current_cache.window_end - self._current_cache.window_start
                        logger.info(
                            f"Worker: Cache window built in {build_time:.3f}s: "
                            f"window=[{self._current_cache.window_start:,}-{self._current_cache.window_end:,}] "
                            f"({window_bytes:,} bytes), "
                            f"entries={len(self._current_cache.byte_order):,}, "
                            f"points_per_byte={len(self._current_cache.byte_order) / float(window_bytes):.3f}"
                        )
                    except Exception as e:
                        logger.error(
                            f"Worker: FATAL ERROR building traversal cache window at offset {self._current_byte_offset:,}: {e}",
                            exc_info=True
                        )
                        # Mark worker as failed
                        with self._control.lock:
                            self._control.stop_flag = True
                        break
                
                # Initialize PhaseState on first chunk
                if self._phase_state is None:
                    self._phase_state = PhaseState()
                    logger.debug("Worker: Created PhaseState for continuous phase")
                
                # Generate PCM audio chunk
                bytes_to_generate = min(
                    self._bytes_per_pcm_chunk,
                    self._file_length - self._current_byte_offset
                )
                
                chunk_pcm_cfg = replace(
                    self._pcm_cfg_base,
                    phase_state=self._phase_state,
                    traversal_cache=self._current_cache,
                )
                
                try:
                    logger.debug(
                        f"Worker: Generating PCM audio: offset={self._current_byte_offset:,}, "
                        f"bytes={bytes_to_generate:,}, has_cache={self._current_cache is not None}"
                    )
                    pcm_samples = generate_pcm_audio(
                        self._file_manager,
                        start_offset=self._current_byte_offset,
                        num_bytes=bytes_to_generate,
                        cfg=chunk_pcm_cfg,
                    )
                    
                    if pcm_samples is None:
                        raise RuntimeError("generate_pcm_audio returned None")
                    
                    if pcm_samples.size == 0:
                        raise RuntimeError(f"generate_pcm_audio returned empty array for {bytes_to_generate} bytes")
                    
                    logger.debug(
                        f"Worker: PCM audio generated: shape={pcm_samples.shape}, "
                        f"dtype={pcm_samples.dtype}, size={pcm_samples.size}"
                    )
                    
                    # Update PhaseState reference (it's mutated during generation)
                    if chunk_pcm_cfg.phase_state is not None:
                        self._phase_state = chunk_pcm_cfg.phase_state
                    
                    # Convert stereo to mono if needed
                    if pcm_samples.ndim == 2 and pcm_samples.shape[1] == 2:
                        pcm_samples = (pcm_samples[:, 0] + pcm_samples[:, 1]) // 2
                    
                    # Ensure 2D shape for ring buffer (samples, channels)
                    if pcm_samples.ndim == 1:
                        pcm_samples = pcm_samples.reshape(-1, 1)
                    
                    # Write to ring buffer (may block if buffer is full)
                    written = 0
                    write_attempts = 0
                    max_write_attempts = 1000  # Prevent infinite loop
                    while written < len(pcm_samples) and not self._control.stop_flag:
                        chunk = pcm_samples[written:]
                        written_this_time = self._ring_buffer.write(chunk)
                        if written_this_time == 0:
                            # Buffer full - wait a bit
                            write_attempts += 1
                            if write_attempts >= max_write_attempts:
                                logger.warning(
                                    f"Worker: Ring buffer write timeout after {max_write_attempts} attempts. "
                                    f"Written {written}/{len(pcm_samples)} samples. Buffer may be stuck."
                                )
                                break
                            time.sleep(0.01)
                        else:
                            written += written_this_time
                            write_attempts = 0  # Reset on successful write
                    
                    if written < len(pcm_samples):
                        logger.warning(
                            f"Worker: Only wrote {written}/{len(pcm_samples)} samples to ring buffer. "
                            f"Buffer may be full or stuck."
                        )
                    
                    # Advance position
                    self._current_byte_offset += bytes_to_generate
                    
                except Exception as e:
                    logger.error(
                        f"Worker: FATAL ERROR generating PCM audio at offset {self._current_byte_offset:,}, "
                        f"bytes={bytes_to_generate:,}: {e}",
                        exc_info=True
                    )
                    # Mark worker as failed
                    with self._control.lock:
                        self._control.stop_flag = True
                    break
        
        except Exception as e:
            logger.error(
                f"Worker: FATAL ERROR in run loop (unhandled exception): {e}",
                exc_info=True
            )
            # Mark worker as failed
            with self._control.lock:
                self._control.stop_flag = True
        except BaseException as e:
            # Catch even KeyboardInterrupt and SystemExit to log them
            logger.critical(
                f"Worker: CRITICAL ERROR (BaseException): {e}",
                exc_info=True
            )
            with self._control.lock:
                self._control.stop_flag = True
            raise  # Re-raise BaseException (KeyboardInterrupt, SystemExit)
        finally:
            logger.info(
                f"TraversalWorker finished: current_offset={self._current_byte_offset:,}, "
                f"file_length={self._file_length:,}, "
                f"ring_buffer_available={self._ring_buffer.available_read()} samples"
            )
    
    def get_current_byte_offset(self) -> int:
        """Get current byte offset (thread-safe)."""
        with self._control.lock:
            return self._current_byte_offset
