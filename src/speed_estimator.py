"""
Speed estimation module using physics-based calculation.
"""

import numpy as np
from collections import deque
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class SpeedEstimator:
    """
    Estimates vehicle speed using physics-based distance-time calculation.
    
    Formula: v = d / t
    - d: distance traveled (meters)
    - t: time elapsed (seconds)
    - v: speed (m/s, converted to km/h)
    """
    
    def __init__(
        self,
        calibrator,
        fps: float,
        smoothing_window: int = 5,
        min_speed_kmh: float = 0.0,
        max_speed_kmh: float = 200.0,
        min_displacement_pixels: float = 2.0
    ):
        """
        Initialize speed estimator.
        
        Args:
            calibrator: Calibrator instance for pixel-to-meter conversion
            fps: Video frame rate (frames per second)
            smoothing_window: Number of frames for moving average
            min_speed_kmh: Minimum speed threshold (km/h)
            max_speed_kmh: Maximum speed threshold (km/h)
            min_displacement_pixels: Minimum pixel displacement to consider as movement
        """
        self.calibrator = calibrator
        self.fps = fps
        self.smoothing_window = smoothing_window
        self.min_speed_kmh = min_speed_kmh
        self.max_speed_kmh = max_speed_kmh
        self.min_displacement_pixels = min_displacement_pixels
        
        # Track history: {track_id: deque of (center, timestamp)}
        self.track_history: Dict[int, deque] = {}
        
        # Speed history for smoothing: {track_id: deque of speeds}
        self.speed_history: Dict[int, deque] = {}
        
        self.frame_count = 0
        
        logger.info(f"SpeedEstimator initialized with FPS={fps}, smoothing_window={smoothing_window}")
    
    def estimate_speed(
        self,
        track_id: int,
        center: np.ndarray
    ) -> Optional[float]:
        """
        Estimate speed for a tracked vehicle.
        
        Args:
            track_id: Unique track ID
            center: Current center point [x, y]
            
        Returns:
            Speed in km/h, or None if insufficient data
        """
        current_time = self.frame_count / self.fps
        
        # Initialize track history if new
        if track_id not in self.track_history:
            self.track_history[track_id] = deque(maxlen=self.smoothing_window * 2)
            self.speed_history[track_id] = deque(maxlen=self.smoothing_window)
        
        # Add current position to history
        self.track_history[track_id].append((center.copy(), current_time))
        
        # Need at least 2 points to calculate speed
        if len(self.track_history[track_id]) < 2:
            return None
        
        # Get previous position
        prev_center, prev_time = self.track_history[track_id][-2]
        
        # Calculate displacement in pixels
        displacement_pixels = np.linalg.norm(center - prev_center)
        
        # Skip if displacement is too small (likely stationary or noise)
        if displacement_pixels < self.min_displacement_pixels:
            self.speed_history[track_id].append(0.0)
            return self._get_smoothed_speed(track_id)
        
        # Convert displacement to meters
        displacement_meters = self.calibrator.pixels_to_meters(prev_center, center)
        
        # Calculate time delta
        time_delta = current_time - prev_time
        
        # Avoid division by zero
        if time_delta <= 0:
            return None
        
        # Calculate speed in m/s
        speed_ms = displacement_meters / time_delta
        
        # Convert to km/h
        speed_kmh = speed_ms * 3.6
        
        # Apply speed limits
        speed_kmh = np.clip(speed_kmh, self.min_speed_kmh, self.max_speed_kmh)
        
        # Add to speed history
        self.speed_history[track_id].append(speed_kmh)
        
        # Return smoothed speed
        return self._get_smoothed_speed(track_id)
    
    def _get_smoothed_speed(self, track_id: int) -> float:
        """
        Get smoothed speed using moving average.
        
        Args:
            track_id: Track ID
            
        Returns:
            Smoothed speed in km/h
        """
        if track_id not in self.speed_history or len(self.speed_history[track_id]) == 0:
            return 0.0
        
        # Calculate moving average
        speeds = list(self.speed_history[track_id])
        smoothed_speed = np.mean(speeds)
        
        return smoothed_speed
    
    def update_frame(self):
        """Update frame counter."""
        self.frame_count += 1
    
    def reset_track(self, track_id: int):
        """
        Reset history for a specific track.
        
        Args:
            track_id: Track ID to reset
        """
        if track_id in self.track_history:
            del self.track_history[track_id]
        if track_id in self.speed_history:
            del self.speed_history[track_id]
    
    def cleanup_old_tracks(self, active_track_ids: set):
        """
        Remove history for tracks that are no longer active.
        
        Args:
            active_track_ids: Set of currently active track IDs
        """
        # Get IDs to remove
        all_track_ids = set(self.track_history.keys())
        inactive_ids = all_track_ids - active_track_ids
        
        # Remove inactive tracks
        for track_id in inactive_ids:
            self.reset_track(track_id)
    
    def get_statistics(self, track_id: int) -> Dict[str, float]:
        """
        Get speed statistics for a track.
        
        Args:
            track_id: Track ID
            
        Returns:
            Dictionary with mean, median, max speed
        """
        if track_id not in self.speed_history or len(self.speed_history[track_id]) == 0:
            return {"mean": 0.0, "median": 0.0, "max": 0.0}
        
        speeds = list(self.speed_history[track_id])
        
        return {
            "mean": np.mean(speeds),
            "median": np.median(speeds),
            "max": np.max(speeds),
            "min": np.min(speeds)
        }
    
    def reset(self):
        """Reset estimator state."""
        self.track_history.clear()
        self.speed_history.clear()
        self.frame_count = 0
        logger.info("SpeedEstimator reset")
