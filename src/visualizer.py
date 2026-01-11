"""
Visualization module for annotating video frames.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from collections import deque
import logging

logger = logging.getLogger(__name__)


class Visualizer:
    """
    Handles visualization and annotation of detection and tracking results.
    """
    
    def __init__(
        self,
        show_bounding_boxes: bool = True,
        show_vehicle_id: bool = True,
        show_vehicle_class: bool = True,
        show_speed: bool = True,
        show_trajectory: bool = True,
        trajectory_length: int = 30,
        font_scale: float = 0.6,
        font_thickness: int = 2,
        box_thickness: int = 2,
        speed_colors: Optional[Dict[str, List[int]]] = None,
        speed_thresholds: Optional[Dict[str, float]] = None
    ):
        """
        Initialize visualizer.
        
        Args:
            show_bounding_boxes: Whether to show bounding boxes
            show_vehicle_id: Whether to show vehicle IDs
            show_vehicle_class: Whether to show vehicle class
            show_speed: Whether to show speed
            show_trajectory: Whether to show trajectory trails
            trajectory_length: Number of points in trajectory
            font_scale: Font scale for text
            font_thickness: Font thickness
            box_thickness: Bounding box thickness
            speed_colors: Color mapping for speed ranges (BGR)
            speed_thresholds: Speed thresholds for color coding
        """
        self.show_bounding_boxes = show_bounding_boxes
        self.show_vehicle_id = show_vehicle_id
        self.show_vehicle_class = show_vehicle_class
        self.show_speed = show_speed
        self.show_trajectory = show_trajectory
        self.trajectory_length = trajectory_length
        self.font_scale = font_scale
        self.font_thickness = font_thickness
        self.box_thickness = box_thickness
        
        # Default speed colors (BGR format)
        self.speed_colors = speed_colors or {
            "low": [0, 255, 0],      # Green
            "medium": [0, 255, 255], # Yellow
            "high": [0, 0, 255]      # Red
        }
        
        # Default speed thresholds
        self.speed_thresholds = speed_thresholds or {
            "low": 40,
            "high": 80
        }
        
        # Trajectory history: {track_id: deque of centers}
        self.trajectories: Dict[int, deque] = {}
        
        # Color palette for different tracks
        self.track_colors: Dict[int, Tuple[int, int, int]] = {}
        
        logger.info("Visualizer initialized")
    
    def annotate_frame(
        self,
        frame: np.ndarray,
        tracks: List,
        speeds: Dict[int, float],
        class_names: Dict[int, str]
    ) -> np.ndarray:
        """
        Annotate frame with detection and tracking results.
        
        Args:
            frame: Input frame (BGR)
            tracks: List of Track objects
            speeds: Dictionary mapping track_id to speed (km/h)
            class_names: Dictionary mapping class_id to class name
            
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        # Get active track IDs
        active_track_ids = {track.track_id for track in tracks}
        
        # Clean up trajectories for inactive tracks
        inactive_track_ids = set(self.trajectories.keys()) - active_track_ids
        for track_id in inactive_track_ids:
            del self.trajectories[track_id]
            if track_id in self.track_colors:
                del self.track_colors[track_id]
        
        for track in tracks:
            track_id = track.track_id
            bbox = track.bbox.astype(int)
            center = track.center.astype(int)
            class_id = track.class_id
            
            # Get or create color for this track
            if track_id not in self.track_colors:
                self.track_colors[track_id] = self._generate_color(track_id)
            color = self.track_colors[track_id]
            
            # Get speed
            speed = speeds.get(track_id, 0.0)
            speed_color = self._get_speed_color(speed)
            
            # Draw bounding box
            if self.show_bounding_boxes:
                cv2.rectangle(
                    annotated,
                    (bbox[0], bbox[1]),
                    (bbox[2], bbox[3]),
                    color,
                    self.box_thickness
                )
            
            # Draw trajectory
            if self.show_trajectory:
                self._draw_trajectory(annotated, track_id, center, color)
            
            # Prepare label text
            label_parts = []
            
            if self.show_vehicle_id:
                label_parts.append(f"ID:{track_id}")
            
            if self.show_vehicle_class:
                class_name = class_names.get(class_id, "unknown")
                label_parts.append(class_name)
            
            if self.show_speed:
                label_parts.append(f"{speed:.1f} km/h")
            
            label = " | ".join(label_parts)
            
            # Draw label background
            if label:
                self._draw_label(annotated, label, (bbox[0], bbox[1] - 10), speed_color)
        
        # Draw frame statistics
        self._draw_statistics(annotated, len(tracks))
        
        return annotated
    
    def _draw_trajectory(
        self,
        frame: np.ndarray,
        track_id: int,
        center: np.ndarray,
        color: Tuple[int, int, int]
    ):
        """Draw trajectory trail for a track."""
        # Initialize trajectory if new
        if track_id not in self.trajectories:
            self.trajectories[track_id] = deque(maxlen=self.trajectory_length)
        
        # Add current center
        self.trajectories[track_id].append(tuple(center))
        
        # Draw trajectory line
        points = list(self.trajectories[track_id])
        if len(points) > 1:
            for i in range(1, len(points)):
                # Fade older points
                alpha = i / len(points)
                thickness = max(1, int(self.box_thickness * alpha))
                cv2.line(frame, points[i-1], points[i], color, thickness)
    
    def _draw_label(
        self,
        frame: np.ndarray,
        text: str,
        position: Tuple[int, int],
        color: Tuple[int, int, int]
    ):
        """Draw text label with background."""
        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            self.font_thickness
        )
        
        # Draw background rectangle
        x, y = position
        y = max(text_height + 5, y)  # Ensure label is within frame
        
        cv2.rectangle(
            frame,
            (x, y - text_height - 5),
            (x + text_width + 5, y + baseline),
            (0, 0, 0),
            -1
        )
        
        # Draw text
        cv2.putText(
            frame,
            text,
            (x + 2, y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            color,
            self.font_thickness,
            cv2.LINE_AA
        )
    
    def _draw_statistics(
        self,
        frame: np.ndarray,
        vehicle_count: int
    ):
        """Draw frame statistics."""
        stats_text = f"Vehicles: {vehicle_count}"
        
        # Position at top-right corner
        (text_width, text_height), baseline = cv2.getTextSize(
            stats_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            self.font_thickness
        )
        
        x = frame.shape[1] - text_width - 10
        y = text_height + 10
        
        # Draw background
        cv2.rectangle(
            frame,
            (x - 5, y - text_height - 5),
            (x + text_width + 5, y + baseline),
            (0, 0, 0),
            -1
        )
        
        # Draw text
        cv2.putText(
            frame,
            stats_text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            (255, 255, 255),
            self.font_thickness,
            cv2.LINE_AA
        )
    
    def _get_speed_color(self, speed: float) -> Tuple[int, int, int]:
        """Get color based on speed value."""
        if speed < self.speed_thresholds["low"]:
            return tuple(self.speed_colors["low"])
        elif speed < self.speed_thresholds["high"]:
            return tuple(self.speed_colors["medium"])
        else:
            return tuple(self.speed_colors["high"])
    
    def _generate_color(self, track_id: int) -> Tuple[int, int, int]:
        """Generate a unique color for a track ID."""
        # Use golden ratio for better color distribution
        golden_ratio = 0.618033988749895
        hue = (track_id * golden_ratio) % 1.0
        
        # Convert HSV to BGR
        hsv = np.array([[[hue * 180, 255, 255]]], dtype=np.uint8)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        
        return tuple(map(int, bgr))
    
    def reset(self):
        """Reset visualizer state."""
        self.trajectories.clear()
        self.track_colors.clear()
        logger.info("Visualizer reset")
