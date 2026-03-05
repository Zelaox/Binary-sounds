"""
Audio Playback Manager
Manages pygame audio playback with position tracking and seeking.
Registry-driven byte-to-sample mapping, no hardcodes, no fallbacks.
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional
import numpy as np
from PyQt5.QtCore import QTimer, QElapsedTimer, pyqtSignal, QObject

# Set up logger for audio playback debugging
logger = logging.getLogger('audio_playback')
if not logger.handlers:
    # Create logs directory if it doesn't exist
    logs_dir = Path('logs')
    logs_dir.mkdir(exist_ok=True)
    
    # Create timestamped log file
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = logs_dir / f'audio_playback_{timestamp}.log'
    
    # File handler
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    file_handler.setLevel(logging.DEBUG)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(
        '[AUDIO] %(asctime)s.%(msecs)03d %(levelname)s: %(message)s',
        datefmt='%H:%M:%S'
    ))
    console_handler.setLevel(logging.DEBUG)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.setLevel(logging.DEBUG)
    
    logger.info(f"Audio playback logging initialized: {log_file}")

from core.audio_generation_engine import (
    AudioConfig,
    generate_audio,
    BYTE_TO_SAMPLE_MAPPERS,
    SAMPLE_TO_BYTE_MAPPERS,
    validate_audio_mappers,
)
from core.file_data_manager import FileDataManager
from core.pcm_audio_engine import PCMAudioConfig, generate_pcm_audio
from core.streaming_audio_manager import StreamingAudioManager


class AudioPlaybackManager(QObject):
    """
    Manages audio playback with position tracking and seeking.
    
    Responsibilities:
    - Generate audio from binary data
    - Track playback position (sample index)
    - Convert between byte offsets and sample indices
    - Handle seeking to specific byte offsets
    - Emit position updates for playhead synchronization
    """
    
    # Signal emitted when playback position changes (byte_offset)
    position_changed = pyqtSignal(int)
    
    # Signal emitted when playback stops
    playback_finished = pyqtSignal()
    
    def __init__(self, data: bytes, audio_cfg: AudioConfig, parent=None, file_manager: FileDataManager = None, projection_cfg = None):
        super().__init__(parent)
        
        self._audio_cfg = audio_cfg
        self._file_manager = file_manager
        self._projection_cfg = projection_cfg
        
        # For transform audio, use StreamingAudioManager as backend (eliminates glitches)
        self._streaming_manager = None
        if audio_cfg.use_transform_audio:
            # CRITICAL: Validate required parameters BEFORE attempting initialization
            # These are required for BOTH streaming and chunk-based fallback
            if file_manager is None:
                raise ValueError("file_manager must be provided when use_transform_audio=True")
            if projection_cfg is None:
                raise ValueError("projection_cfg must be provided when use_transform_audio=True")
            
            try:
                # Try to use streaming audio manager (requires sounddevice)
                self._streaming_manager = StreamingAudioManager(
                    file_manager=file_manager,
                    audio_cfg=audio_cfg,
                    projection_cfg=projection_cfg,
                    parent=self
                )
                # Check if streaming manager is actually available
                if not self._streaming_manager._sounddevice_available:
                    logger.warning("StreamingAudioManager created but sounddevice not available, falling back to chunk-based")
                    self._streaming_manager = None
                    # Fall through to old implementation
                else:
                    # Forward signals from streaming manager
                    self._streaming_manager.position_changed.connect(self.position_changed.emit)
                    self._streaming_manager.playback_finished.connect(self.playback_finished.emit)
                    logger.info("Using StreamingAudioManager for transform audio (glitch-free playback)")
                    # Skip old chunk-based initialization when streaming works
                    self._samples = None
                    self._sample_rate = audio_cfg.generator_params.get('sample_rate', 44100)
                    self._data_len = file_manager.get_data_length()
                    self._data = None  # Not used in transform mode
                    self._byte_to_sample = lambda offset, params: offset
                    self._sample_to_byte = lambda sample, data_len, params: min(sample, data_len - 1)
                    # Store traversal info for compatibility
                    transform_params = dict(audio_cfg.transform_params or {})
                    self._traversal_model_id = transform_params.pop('_traversal_model_id', None)
                    self._traversal_params = transform_params.pop('_traversal_params', {})
                    self._traversal_cache = None
                    self._projection_cfg_for_traversal = projection_cfg
                    # Initialize minimal pygame state (for compatibility, but not used)
                    self._pygame_available = False
                    self._is_playing = False
                    self._dedicated_channel = None
                    self._channel = None
                    self._sound = None
                    self._playback_lock = False
                    self._playback_start_timer = QElapsedTimer()
                    self._playback_start_sample = 0
                    self._current_sample = 0
                    self._resume_count = 0
                    self._chunk_queue = []
                    self._chunk_timer = None
                    self._position_timer = QTimer(self)
                    self._position_timer.timeout.connect(self._update_position)
                    self._position_timer.setInterval(50)  # 20 updates/sec for small files
                    return  # Early return - streaming manager handles everything
            except Exception as e:
                logger.warning(f"Failed to initialize StreamingAudioManager, falling back to chunk-based: {e}", exc_info=True)
                # Fall through to old implementation
                self._streaming_manager = None
            
            # Fallback to chunk-based implementation (when streaming fails)
            # NOTE: file_manager and projection_cfg are already validated above
            self._data_len = file_manager.get_data_length()
            self._data = None  # Not used in transform mode
            self._byte_to_sample = lambda offset, params: offset
            self._sample_to_byte = lambda sample, data_len, params: min(sample, data_len - 1)
            # Store traversal info for compatibility
            transform_params = dict(audio_cfg.transform_params or {})
            self._traversal_model_id = transform_params.pop('_traversal_model_id', None)
            self._traversal_params = transform_params.pop('_traversal_params', {})
            self._traversal_cache = None
            self._projection_cfg_for_traversal = projection_cfg
        
        # CRITICAL: Raw byte playback is disabled - only transform-audio is allowed
        if not audio_cfg.use_transform_audio:
            raise ValueError(
                "Raw byte playback is disabled. "
                "Transform-aware audio (use_transform_audio=True) is required. "
                "Audio must derive from projection geometry, not raw bytes."
            )
        
        # Determine data source and length (transform-audio only)
        if file_manager is None:
            raise ValueError("file_manager must be provided when use_transform_audio=True")
        if projection_cfg is None:
            raise ValueError("projection_cfg must be provided when use_transform_audio=True")
        self._data_len = file_manager.get_data_length()
        self._data = None  # Not used in transform mode
        
        # Generate audio based on mode
        if audio_cfg.use_transform_audio:
            # Use transform-aware PCM engine
            # Get sample rate from generator params (required for transform mode)
            sample_rate = audio_cfg.generator_params.get('sample_rate')
            if sample_rate is None:
                raise ValueError("sample_rate must be provided in generator_params when use_transform_audio=True")
            
            # Audio transform is derived from projection type (source of truth)
            transform_params = dict(audio_cfg.transform_params or {})
            
            # Extract traversal model from transform_params if present
            traversal_model_id = transform_params.pop('_traversal_model_id', None)
            traversal_params = transform_params.pop('_traversal_params', {})
            
            # Store traversal info for playhead visualization
            self._traversal_model_id = traversal_model_id
            self._traversal_params = traversal_params
            self._projection_cfg_for_traversal = projection_cfg  # Store for cache building
            
            # CRITICAL: Build traversal cache for audio generation (not just playhead)
            # This ensures traversal models (circular_sweep, etc.) actually affect audio playback
            self._traversal_cache = None
            if traversal_model_id:
                try:
                    from core.traversal_cache import build_traversal_cache
                    from registries.traversal_models import get_traversal_model
                    from core.projection_transforms import PROJECTION_TRANSFORMS
                    
                    traversal_model = get_traversal_model(traversal_model_id)
                    projection_transform = PROJECTION_TRANSFORMS[projection_cfg.projection_type]
                    
                    # Build cache for full file (or limited size for large files to avoid UI freeze)
                    MAX_INITIAL_BYTES = 1_200_000  # 1.2MB initial generation limit
                    cache_bytes = min(self._data_len, MAX_INITIAL_BYTES)
                    
                    # Merge traversal params with projection params for cache building
                    cache_params = dict(projection_cfg.projection_params or {})
                    cache_params.update(traversal_params)
                    
                    self._traversal_cache = build_traversal_cache(
                        file_manager=file_manager,
                        projection_transform=projection_transform,
                        projection_params=cache_params,
                        traversal_model=traversal_model,
                        num_bytes=cache_bytes,
                        start_offset=0
                    )
                    logger.info(f"Built traversal cache for audio: {len(self._traversal_cache.byte_order)} entries (model={traversal_model_id})")
                except Exception as e:
                    logger.error(f"Failed to build traversal cache: {e}", exc_info=True)
                    raise ValueError(f"Failed to build traversal cache for model '{traversal_model_id}': {e}") from e
            
            # Merge traversal params into transform_params if needed
            # (Some traversal params might be used by audio transforms)
            
            pcm_cfg = PCMAudioConfig(
                sample_rate=sample_rate,
                # audio_transform removed - derived from projection_type
                transform_params=transform_params,
                projection_type=projection_cfg.projection_type,
                projection_params=projection_cfg.projection_params or {},
                chunk_size=12288,  # 3x increased from 4096 for better performance
                traversal_model_id=traversal_model_id,
                traversal_cache=self._traversal_cache  # Pass cache here
            )
            # Generate PCM from full file
            # LIMIT: For very large files, only generate a preview initially to avoid UI freeze
            # Full generation can happen on-demand during playback
            MAX_INITIAL_BYTES = 1_200_000  # 1.2MB initial generation limit (3x increased from 400KB)
            initial_bytes = min(self._data_len, MAX_INITIAL_BYTES)
            
            print(f"Generating audio preview: {initial_bytes} bytes (of {self._data_len} total)...")
            self._samples = generate_pcm_audio(
                file_manager,
                start_offset=0,
                num_bytes=initial_bytes,
                cfg=pcm_cfg
            )
            print(f"Audio preview generated: {len(self._samples)} samples")
            # Transform-aware audio is stereo (n_samples, 2)
            # Convert to mono for compatibility with existing playback code
            if self._samples.ndim == 2 and self._samples.shape[1] == 2:
                # Average left and right channels
                self._samples = (self._samples[:, 0] + self._samples[:, 1]) // 2
            self._sample_rate = pcm_cfg.sample_rate
            # For transform-aware mode, byte-to-sample is 1:1 (one sample per byte)
            self._byte_to_sample = lambda offset, params: offset
            self._sample_to_byte = lambda sample, data_len, params: min(sample, data_len - 1)
            
            # Debug: Verify sample count matches data length
            if len(self._samples) != self._data_len:
                print(f"Warning: Sample count ({len(self._samples)}) doesn't match data length ({self._data_len})")
            else:
                print(f"Audio generated: {len(self._samples)} samples for {self._data_len} bytes ({len(self._samples) / self._sample_rate:.2f} seconds)")
        
        if self._sample_rate <= 0:
            raise ValueError(f"Invalid sample_rate: {self._sample_rate}")
        
        # Playback state
        self._sound = None
        self._channel = None  # Will be set to a dedicated mixer channel
        self._dedicated_channel = None  # Dedicated channel for single-channel playback
        self._is_playing = False
        self._playback_lock = False  # Guard to prevent concurrent playback starts
        self._playback_start_timer = QElapsedTimer()
        self._playback_start_sample = 0
        self._current_sample = 0
        self._resume_count = 0  # Track resume attempts to prevent infinite loops
        self._chunk_queue = []  # Queue of audio chunks for chunked playback
        self._chunk_timer = None  # Timer for chunked playback
        
        # Position tracking timer - throttled for performance
        # Update less frequently to reduce UI repaint load
        self._position_timer = QTimer(self)
        self._position_timer.timeout.connect(self._update_position)
        # Adaptive interval: larger files get slower updates
        # Use _data_len instead of len(data) since data can be None in transform-aware mode
        if self._data_len > 10_000_000:  # > 10MB
            self._position_timer.setInterval(100)  # 10 updates/sec for large files
        elif self._data_len > 1_000_000:  # > 1MB
            self._position_timer.setInterval(66)  # ~15 updates/sec for medium files
        else:
            self._position_timer.setInterval(50)  # 20 updates/sec for small files
        
        # Initialize pygame mixer (if available)
        self._pygame_available = False
        try:
            import pygame
            self._pygame = pygame
            self._pygame_available = True
            # Initialize mixer and reserve a dedicated channel for single-channel playback
            if not self._pygame.mixer.get_init():
                self._pygame.mixer.pre_init(
                    frequency=self._sample_rate,
                    size=-16,
                    channels=1,
                    buffer=1024
                )
                self._pygame.mixer.init()
            # Reserve channel 0 as our dedicated playback channel (ensures single-channel playback)
            self._dedicated_channel = self._pygame.mixer.Channel(0)
            logger.info(f"Initialized dedicated mixer channel 0, sample_rate={self._sample_rate}")
        except ImportError:
            self._pygame_available = False
            logger.warning("pygame not available - audio playback disabled")
        except Exception as e:
            logger.error(f"Failed to initialize pygame mixer: {e}", exc_info=True)
            self._pygame_available = False
    
    def play_from_offset(self, byte_offset: int) -> None:
        """
        Start playback from specified byte offset.
        
        Args:
            byte_offset: Byte position to start from (0 to len(data)-1)
        
        Raises:
            ValueError: If byte_offset is invalid or pygame not available
        """
        logger.debug(f"play_from_offset called: byte_offset={byte_offset}, data_len={self._data_len}")
        
        # Use streaming manager if available (transform audio)
        if self._streaming_manager is not None:
            try:
                self._streaming_manager.play_from_offset(byte_offset)
                self._is_playing = True
                return
            except Exception as e:
                logger.error(f"Streaming manager play_from_offset failed: {e}", exc_info=True)
                raise
        
        # Fall back to old chunk-based implementation
        if not self._pygame_available:
            raise ValueError("pygame not available. Install with: pip install pygame")
        
        # CRITICAL: Validate and clamp byte_offset to prevent crash
        if byte_offset < 0:
            logger.warning(f"byte_offset {byte_offset} < 0, clamping to 0")
            byte_offset = 0
        elif byte_offset >= self._data_len:
            logger.warning(f"byte_offset {byte_offset} >= data_len {self._data_len}, clamping to {self._data_len - 1}")
            byte_offset = max(0, self._data_len - 1)
        
        # Convert byte offset to sample index
        sample_index = self._byte_to_sample(byte_offset, self._audio_cfg.generator_params)
        
        # CRITICAL: Validate and clamp sample_index to prevent crash
        if self._samples is None:
            raise ValueError("Audio samples not generated - cannot play")
        
        if sample_index < 0:
            logger.warning(f"sample_index {sample_index} < 0, clamping to 0")
            sample_index = 0
        elif sample_index >= len(self._samples):
            logger.warning(f"sample_index {sample_index} >= samples {len(self._samples)}, clamping to {len(self._samples) - 1}")
            sample_index = max(0, len(self._samples) - 1)
            # Recalculate byte_offset from clamped sample to keep in sync
            byte_offset = self._sample_to_byte(sample_index, self._data_len, self._audio_cfg.generator_params)
        
        # CRITICAL: Prevent concurrent playback starts (causes echo from overlapping channels)
        if self._playback_lock:
            logger.warning(f"play_from_offset BLOCKED: playback_lock already set (concurrent call detected!)")
            return
        self._playback_lock = True
        logger.debug(f"play_from_offset: acquired playback_lock, sample_index={sample_index}")
        
        try:
            # Registry-driven single-channel enforcement
            from registries.playback_config import get_playback_config
            dedup_enabled = get_playback_config('deduplication_enabled')
            stop_existing_on_start = get_playback_config('stop_existing_on_start')

            # CRITICAL: Stop any existing playback BEFORE starting new one to prevent echo.
            # Use dedicated channel to ensure only one channel ever plays.
            if dedup_enabled:
                # Check if channel is currently playing before stopping
                was_busy = False
                if self._dedicated_channel is not None:
                    try:
                        was_busy = self._dedicated_channel.get_busy()
                        if was_busy:
                            logger.warning(f"play_from_offset: STOPPING busy dedicated channel (was playing, starting new playback)")
                        self._dedicated_channel.stop()
                    except Exception as e:
                        logger.error(f"play_from_offset: Error stopping dedicated channel: {e}")
                
                # Also stop any legacy channel reference (defensive)
                if self._channel is not None and hasattr(self._channel, 'get_busy'):
                    try:
                        legacy_busy = self._channel.get_busy()
                        if legacy_busy:
                            logger.warning(f"play_from_offset: STOPPING busy legacy channel (overlapping playback detected!)")
                            self._channel.stop()
                    except Exception as e:
                        logger.debug(f"play_from_offset: Error checking/stopping legacy channel: {e}")
                
                # Stop chunk timer and clear queue
                if self._chunk_timer:
                    self._chunk_timer.stop()
                    logger.debug(f"play_from_offset: Stopped chunk timer")
                queue_size = len(self._chunk_queue)
                if queue_size > 0:
                    logger.warning(f"play_from_offset: Clearing chunk queue with {queue_size} pending chunks")
                self._chunk_queue.clear()
                
                # Ensure internal state is consistent
                if self._is_playing:
                    logger.debug(f"play_from_offset: Resetting _is_playing flag (was True)")
                self._is_playing = False
                self._position_timer.stop()
        finally:
            # Release lock after setup (but before actual playback starts)
            # The lock prevents concurrent calls, not the playback itself
            pass
        
        # Reset resume count when starting fresh playback
        if sample_index == 0:
            self._resume_count = 0
        
        # Create sound from remaining samples
        if self._samples is None:
            raise ValueError("Audio samples not generated - cannot play")
        
        remaining_samples = self._samples[sample_index:]
        if len(remaining_samples) == 0:
            return
        
        # Pygame has buffer limits - play in chunks for long sounds
        # Use chunks of ~10 seconds (sample_rate * 10) to reduce glitches and gaps
        # Larger chunks = fewer transitions = smoother playback
        max_chunk_samples = self._sample_rate * 10  # 10 seconds max per chunk (increased from 2s)
        
        if len(remaining_samples) > max_chunk_samples:
            # Chunked playback for long sounds
            self._chunk_queue = []
            chunk_start = 0
            num_chunks = 0
            while chunk_start < len(remaining_samples):
                chunk_end = min(chunk_start + max_chunk_samples, len(remaining_samples))
                chunk = remaining_samples[chunk_start:chunk_end]
                self._chunk_queue.append((sample_index + chunk_start, chunk))
                chunk_start = chunk_end
                num_chunks += 1
            logger.info(f"play_from_offset: Queued {num_chunks} chunks ({len(remaining_samples)} samples, {len(remaining_samples)/self._sample_rate:.2f}s)")
            
            # Start playing first chunk
            self._play_chunk_from_queue()
        else:
            # Short sound - play all at once
            self._chunk_queue = []
            logger.info(f"play_from_offset: Playing single chunk ({len(remaining_samples)} samples, {len(remaining_samples)/self._sample_rate:.2f}s)")
            self._play_sound_chunk(sample_index, remaining_samples)
        
        self._is_playing = True
        self._playback_start_sample = sample_index
        self._current_sample = sample_index
        self._playback_start_timer.start()
        
        # Start position tracking
        self._position_timer.start()
        
        # Release playback lock now that playback has started
        self._playback_lock = False
        logger.debug(f"play_from_offset: Released playback_lock, playback started")
    
    def _play_sound_chunk(self, start_sample: int, chunk_samples: np.ndarray) -> None:
        """Play a single chunk of audio samples using dedicated channel (single-channel enforcement)."""
        if len(chunk_samples) == 0:
            logger.warning(f"_play_sound_chunk: Empty chunk at start_sample={start_sample}")
            return
        
        logger.debug(f"_play_sound_chunk: start_sample={start_sample}, chunk_size={len(chunk_samples)} samples ({len(chunk_samples)/self._sample_rate:.3f}s)")
        
        # CRITICAL: Ensure dedicated channel is stopped before playing new chunk
        # This prevents overlapping playback (echo artifact)
        if self._dedicated_channel is not None:
            was_busy = False
            try:
                was_busy = self._dedicated_channel.get_busy()
                if was_busy:
                    logger.warning(f"_play_sound_chunk: Channel was BUSY before stopping (overlap risk!)")
                self._dedicated_channel.stop()
            except Exception as e:
                logger.error(f"_play_sound_chunk: Error stopping dedicated channel: {e}")
        
        # Ensure correct shape for pygame
        actual_channels = self._get_mixer_channels()
        if actual_channels == 1:
            samples_reshaped = chunk_samples.reshape(-1, 1)
        else:
            samples_multi = np.tile(chunk_samples.reshape(-1, 1), (1, actual_channels))
            samples_reshaped = samples_multi
        
        try:
            self._sound = self._pygame.sndarray.make_sound(samples_reshaped)
            # Use dedicated channel for playback (ensures single-channel, no overlap)
            if self._dedicated_channel is not None:
                self._dedicated_channel.play(self._sound)
                self._channel = self._dedicated_channel  # Keep reference for compatibility
                logger.debug(f"_play_sound_chunk: Playing on dedicated channel, sound created")
            else:
                # Fallback if dedicated channel not available (shouldn't happen)
                logger.error(f"_play_sound_chunk: Dedicated channel not available, using fallback!")
                self._channel = self._sound.play()
        except Exception as e:
            logger.error(f"_play_sound_chunk: Failed to play audio chunk: {e}", exc_info=True)
            raise ValueError(f"Failed to play audio chunk: {e}") from e
    
    def _play_chunk_from_queue(self) -> None:
        """Play next chunk from queue."""
        if not self._chunk_queue:
            # Queue empty - playback finished
            if self._samples is not None and self._current_sample < len(self._samples) - 1:
                # Still have samples left - this shouldn't happen
                logger.warning(f"_play_chunk_from_queue: Queue empty but {len(self._samples) - self._current_sample} samples remain")
            else:
                logger.debug(f"_play_chunk_from_queue: Queue empty, playback finished")
            return
        
        queue_size = len(self._chunk_queue)
        chunk_start_sample, chunk_samples = self._chunk_queue.pop(0)
        logger.debug(f"_play_chunk_from_queue: Playing chunk {queue_size - len(self._chunk_queue)}/{queue_size}, start_sample={chunk_start_sample}")
        self._play_sound_chunk(chunk_start_sample, chunk_samples)
        
        # Set up timer to play next chunk when current finishes
        if self._chunk_queue:
            # Calculate duration of current chunk
            chunk_duration_ms = (len(chunk_samples) / self._sample_rate) * 1000.0
            if self._chunk_timer is None:
                self._chunk_timer = QTimer(self)
                self._chunk_timer.timeout.connect(self._on_chunk_finished)
            self._chunk_timer.setSingleShot(True)
            # FIXED: Start timer at full duration (1.0) instead of 0.95 to prevent overlap
            # Better: Use channel.get_busy() polling to detect actual finish (see _on_chunk_finished)
            self._chunk_timer.start(int(chunk_duration_ms * 1.0))  # Start exactly when chunk should end
    
    def _on_chunk_finished(self) -> None:
        """Handle chunk finished - play next chunk."""
        if not self._is_playing:
            return
        
        # FIXED: Check if channel is actually finished before starting next chunk
        # This prevents overlap when timer fires early
        if self._dedicated_channel is not None:
            try:
                if self._dedicated_channel.get_busy():
                    # Channel still playing - wait a bit more
                    # Restart timer with shorter interval to poll again
                    if self._chunk_timer:
                        self._chunk_timer.start(50)  # Poll every 50ms until actually finished
                    return
            except Exception as e:
                logger.debug(f"_on_chunk_finished: Error checking channel busy: {e}")
        
        # Channel is finished - safe to start next chunk
        # Update current sample based on what we just played
        if self._chunk_queue:
            next_chunk_start, next_chunk = self._chunk_queue[0]
            # Update playback start to the new chunk's start
            self._playback_start_sample = next_chunk_start
            self._current_sample = next_chunk_start
            # Restart timer for new chunk
            self._playback_start_timer.start()
        
        # Play next chunk
        self._play_chunk_from_queue()
    
    def pause(self) -> None:
        """Pause audio playback."""
        logger.debug(f"pause called: _is_playing={self._is_playing}")
        
        # Use streaming manager if available
        if self._streaming_manager is not None:
            self._streaming_manager.pause()
            self._is_playing = False
            return
        
        # Fall back to old chunk-based implementation
        # Stop dedicated channel (single source of truth)
        if self._dedicated_channel is not None:
            try:
                was_busy = self._dedicated_channel.get_busy()
                self._dedicated_channel.stop()
                if was_busy:
                    logger.debug(f"pause: Stopped busy dedicated channel")
            except Exception as e:
                logger.debug(f"pause: Error stopping dedicated channel: {e}")
        
        # Also stop legacy channel reference (defensive)
        if self._channel is not None:
            try:
                if hasattr(self._channel, 'stop'):
                    self._channel.stop()
            except Exception as e:
                logger.debug(f"pause: Error stopping legacy channel: {e}")
        
        if self._chunk_timer is not None:
            self._chunk_timer.stop()
        
        if self._is_playing:
            logger.info(f"pause: Playback paused")
        self._is_playing = False
        self._position_timer.stop()
        queue_size = len(self._chunk_queue)
        if queue_size > 0:
            logger.debug(f"pause: Cleared {queue_size} chunks from queue")
        self._chunk_queue = []
    
    def resume(self) -> None:
        """Resume playback from current position."""
        # Use streaming manager if available
        if self._streaming_manager is not None:
            try:
                self._streaming_manager.resume()
                self._is_playing = True
                return
            except Exception as e:
                logger.error(f"Streaming manager resume failed: {e}", exc_info=True)
                raise
        
        # Fall back to old chunk-based implementation
        if not self._pygame_available:
            raise ValueError("pygame not available")
        
        if self._samples is None:
            self._is_playing = False
            return
        
        if self._current_sample >= len(self._samples):
            self._is_playing = False
            self.playback_finished.emit()
            return
        
        # Resume from current sample position
        # Use the current calculated position, not the byte offset, to avoid rounding errors
        try:
            self.play_from_offset(self._sample_to_byte(
                self._current_sample,
                self._data_len,
                self._audio_cfg.generator_params
            ))
        except Exception as e:
            # If resume fails, mark as finished
            print(f"Resume failed: {e}")
            self._is_playing = False
            self.playback_finished.emit()
    
    def seek_to_offset(self, byte_offset: int) -> None:
        """
        Seek audio to specified byte offset.
        
        If currently playing, continues playback from new position.
        
        Args:
            byte_offset: Byte position to seek to
        """
        # Use streaming manager if available
        if self._streaming_manager is not None:
            self._streaming_manager.seek_to_offset(byte_offset)
            self._current_byte_offset = byte_offset
            return
        
        # Fall back to old chunk-based implementation
        was_playing = self._is_playing
        
        self.pause()
        
        if was_playing:
            self.play_from_offset(byte_offset)
        else:
            # Just update current position without playing
            if self._samples is not None:
                sample_index = self._byte_to_sample(byte_offset, self._audio_cfg.generator_params)
                self._current_sample = min(sample_index, len(self._samples) - 1)
            else:
                self._current_sample = 0
    
    def get_current_byte_offset(self) -> int:
        """
        Get current playback position as byte offset.
        
        Returns:
            Current byte offset (0 to len(data)-1)
        """
        # Use streaming manager if available
        if self._streaming_manager is not None:
            return self._streaming_manager.get_current_byte_offset()
        
        # Fall back to old chunk-based implementation
        if not self._is_playing:
            # Return last known position
            if self._samples is None:
                return 0
            
            logical_pos = self._sample_to_byte(
                self._current_sample,
                self._data_len,
                self._audio_cfg.generator_params
            )
            
            # If using traversal model, convert logical position to actual byte offset
            if self._audio_cfg.use_transform_audio and self._traversal_model_id:
                # Build traversal cache on-demand if not already built
                if self._traversal_cache is None:
                    self._build_traversal_cache_for_playhead()
                
                # Use cache to convert logical position to byte offset
                if self._traversal_cache is not None:
                    cache_size = len(self._traversal_cache.byte_order)
                    if logical_pos < cache_size:
                        return self._traversal_cache.logical_to_byte(logical_pos)
                    else:
                        return self._traversal_cache.logical_to_byte(cache_size - 1)
            
            return logical_pos
        
        # Calculate current sample based on elapsed time
        if not self._playback_start_timer.isValid():
            return 0
        
        elapsed_ms = self._playback_start_timer.elapsed()
        elapsed_samples = int((elapsed_ms / 1000.0) * self._sample_rate)
        current_sample = self._playback_start_sample + elapsed_samples
        
        # Clamp to valid range
        if self._samples is not None:
            current_sample = max(0, min(current_sample, len(self._samples) - 1))
        else:
            current_sample = 0
        self._current_sample = current_sample
        
        # Get logical position (time position in playback)
        logical_pos = self._sample_to_byte(
            current_sample,
            self._data_len,
            self._audio_cfg.generator_params
        )
        
        # If using traversal model, convert logical position to actual byte offset
        if self._audio_cfg.use_transform_audio and self._traversal_model_id:
            # Build traversal cache on-demand if not already built
            if self._traversal_cache is None:
                self._build_traversal_cache_for_playhead()
            
            # Use cache to convert logical position to byte offset
            if self._traversal_cache is not None:
                # Clamp logical_pos to cache size
                cache_size = len(self._traversal_cache.byte_order)
                if logical_pos < cache_size:
                    return self._traversal_cache.logical_to_byte(logical_pos)
                else:
                    # Beyond cache - use last cache entry
                    return self._traversal_cache.logical_to_byte(cache_size - 1)
        
        # Sequential traversal or no traversal model: logical position = byte offset
        return logical_pos
    
    def _build_traversal_cache_for_playhead(self) -> None:
        """Build traversal cache for playhead visualization (on-demand, limited size)."""
        if not self._audio_cfg.use_transform_audio:
            return
        if not self._traversal_model_id:
            return
        if self._file_manager is None or self._projection_cfg_for_traversal is None:
            return
        
        try:
            from registries.traversal_models import get_traversal_model
            from core.traversal_cache import TraversalCache
            from core.projection_transforms import PROJECTION_TRANSFORMS
            import numpy as np
            
            # Get traversal model
            traversal_model = get_traversal_model(self._traversal_model_id)
            
            # Get projection transform
            projection_type = self._projection_cfg_for_traversal.projection_type
            if projection_type not in PROJECTION_TRANSFORMS:
                return
            
            projection_transform = PROJECTION_TRANSFORMS[projection_type]
            projection_params = self._projection_cfg_for_traversal.projection_params or {}
            
            # Build cache for playhead (limited to preview size to avoid freeze)
            MAX_PLAYHEAD_CACHE_BYTES = 100_000  # 100KB for playhead visualization
            cache_bytes = min(self._data_len, MAX_PLAYHEAD_CACHE_BYTES)
            
            # Compute coordinates for all bytes (needed by traversal model)
            coordinates = []
            for i in range(cache_bytes):
                chunk = self._file_manager.get_data_slice(i, 1)
                if chunk:
                    byte_value = chunk[0]
                    x, y = projection_transform.project(i, int(byte_value), projection_params)
                    coordinates.append([x, y])
                else:
                    coordinates.append([0.0, 0.0])
            
            if len(coordinates) == 0:
                return
            
            coordinates = np.array(coordinates, dtype=np.float32)
            
            # Merge traversal params with projection params (traversal model needs both)
            traversal_params = {**projection_params, **self._traversal_params}
            
            # Build byte_order by calling traversal model for each logical position
            byte_order = []
            for logical_pos in range(cache_bytes):
                byte_offset = traversal_model.logical_to_byte_offset(
                    logical_pos,
                    cache_bytes,
                    coordinates,
                    traversal_params
                )
                byte_order.append(byte_offset)
            
            byte_order = np.array(byte_order, dtype=np.int64)
            
            # Build reverse map
            reverse_map = np.zeros(cache_bytes, dtype=np.int64)
            for logical_pos, byte_offset in enumerate(byte_order):
                if 0 <= byte_offset < cache_bytes:
                    reverse_map[byte_offset] = logical_pos
            
            # Create cache
            self._traversal_cache = TraversalCache(
                model_id=self._traversal_model_id,
                byte_order=byte_order,
                reverse_map=reverse_map
            )
        except Exception as e:
            # If cache build fails, fall back to sequential
            print(f"Warning: Failed to build traversal cache for playhead: {e}")
            import traceback
            traceback.print_exc()
            self._traversal_cache = None
    
    def is_playing(self) -> bool:
        """Check if audio is currently playing."""
        # Use streaming manager if available
        if self._streaming_manager is not None:
            return self._streaming_manager.is_playing()
        
        # Fall back to old chunk-based implementation
        if not self._pygame_available:
            return False
        
        if not self._is_playing:
            return False
        
        # Check pygame mixer state using dedicated channel (single source of truth)
        try:
            if self._dedicated_channel is not None:
                # Channel.get_busy() returns True if playing
                busy = self._dedicated_channel.get_busy()
                # Don't emit finished here - let _update_position handle it
                # This allows proper checking for early stops and resuming
                return busy
            # Fallback to legacy channel check
            if self._channel is not None:
                busy = self._channel.get_busy()
                return busy
            return False
        except Exception:
            # If check fails, assume not playing
            self._is_playing = False
            return False
    
    def get_duration_samples(self) -> int:
        """Get total number of samples in generated audio."""
        # Use streaming manager if available
        if self._streaming_manager is not None:
            return self._streaming_manager.get_duration_samples()
        
        # Fall back to old chunk-based implementation
        return len(self._samples) if self._samples is not None else 0
    
    def get_duration_bytes(self) -> int:
        """Get total data length in bytes."""
        return self._data_len
    
    def _update_position(self) -> None:
        """Update playback position and emit signal."""
        if not self._is_playing:
            self._position_timer.stop()
            return
        
        # Check pygame state and chunk queue using dedicated channel
        try:
            channel_to_check = self._dedicated_channel if self._dedicated_channel is not None else self._channel
            if channel_to_check is not None:
                busy = channel_to_check.get_busy()
                if not busy:
                    # If we have queued chunks, let the chunk handler advance playback.
                    if self._chunk_queue:
                        self._on_chunk_finished()
                        return
                    
                    # No more chunks: treat as finished. We do NOT try to "resume"
                    # based on duration heuristics – pygame is the source of truth.
                    if self._samples is not None:
                        self._current_sample = len(self._samples) - 1
                    # get_current_byte_offset() already converts logical to byte offset using traversal model
                    final_byte_offset = self.get_current_byte_offset()
                    self.position_changed.emit(final_byte_offset)
                    self._is_playing = False
                    self._position_timer.stop()
                    if self._chunk_timer:
                        self._chunk_timer.stop()
                    self.playback_finished.emit()
                    return
        except Exception as e:
            # If check fails, continue with normal position tracking but log once
            print(f"Position update error: {e}")
        
        # Update position based on elapsed time
        # get_current_byte_offset() already converts logical to byte offset using traversal model
        byte_offset = self.get_current_byte_offset()
        self.position_changed.emit(byte_offset)
        
        # Check if reached end based on calculated position
        if self._samples is not None and self._current_sample >= len(self._samples) - 1:
            # Ensure we're exactly at the end
            self._current_sample = len(self._samples) - 1
            # get_current_byte_offset() already converts logical to byte offset using traversal model
            final_byte_offset = self.get_current_byte_offset()
            self.position_changed.emit(final_byte_offset)
            self.pause()
            self.playback_finished.emit()
    
    def _get_mixer_channels(self) -> int:
        """Get actual mixer channel count."""
        if not self._pygame_available:
            return 1
        
        try:
            # Initialize mixer if needed
            if not self._pygame.mixer.get_init():
                self._pygame.mixer.pre_init(
                    frequency=self._sample_rate,
                    size=-16,
                    channels=1,
                    buffer=1024
                )
                self._pygame.mixer.init()
            
            mixer_info = self._pygame.mixer.get_init()
            if mixer_info:
                return mixer_info[2]  # channels
            return 1
        except Exception:
            return 1
