"""
Multi-object tracking module using ByteTrack algorithm.
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class Track:
    """Represents a tracked object."""
    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    center: np.ndarray  # [cx, cy]
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    
    def update(self, bbox: np.ndarray, confidence: float):
        """Update track with new detection."""
        self.bbox = bbox
        self.confidence = confidence
        self.center = np.array([
            (bbox[0] + bbox[2]) / 2,
            (bbox[1] + bbox[3]) / 2
        ])
        self.hits += 1
        self.time_since_update = 0
        self.age += 1
    
    def predict(self):
        """Predict next position (simple constant velocity model)."""
        self.time_since_update += 1
        self.age += 1


class VehicleTracker:
    """
    Multi-object tracker using ByteTrack algorithm.
    
    Maintains stable IDs for detected vehicles across frames using
    a combination of high and low confidence detections.
    """
    
    def __init__(
        self,
        track_thresh: float = 0.5,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        min_box_area: int = 100
    ):
        """
        Initialize vehicle tracker.
        
        Args:
            track_thresh: Detection confidence threshold for tracking
            track_buffer: Number of frames to keep lost tracks
            match_thresh: IOU threshold for matching detections to tracks
            min_box_area: Minimum bounding box area to consider
        """
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.min_box_area = min_box_area
        
        self.tracks: List[Track] = []
        self.next_id = 1
        self.frame_count = 0
        
        logger.info(f"Initialized VehicleTracker with track_thresh={track_thresh}")
    
    def update(
        self,
        bboxes: np.ndarray,
        confidences: np.ndarray,
        class_ids: np.ndarray
    ) -> List[Track]:
        """
        Update tracks with new detections.
        
        Args:
            bboxes: Array of shape (N, 4) with format [x1, y1, x2, y2]
            confidences: Array of shape (N,) with confidence scores
            class_ids: Array of shape (N,) with class IDs
            
        Returns:
            List of active tracks
        """
        self.frame_count += 1
        
        # Filter detections by minimum box area
        if len(bboxes) > 0:
            areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
            valid_mask = areas >= self.min_box_area
            bboxes = bboxes[valid_mask]
            confidences = confidences[valid_mask]
            class_ids = class_ids[valid_mask]
        
        # Separate high and low confidence detections
        high_conf_mask = confidences >= self.track_thresh
        high_bboxes = bboxes[high_conf_mask]
        high_confidences = confidences[high_conf_mask]
        high_class_ids = class_ids[high_conf_mask]
        
        low_conf_mask = ~high_conf_mask
        low_bboxes = bboxes[low_conf_mask]
        low_confidences = confidences[low_conf_mask]
        low_class_ids = class_ids[low_conf_mask]
        
        # First association: high confidence detections with existing tracks
        unmatched_tracks, unmatched_high_dets = self._associate_detections(
            high_bboxes, high_confidences, high_class_ids, self.tracks
        )
        
        # Second association: low confidence detections with unmatched tracks
        if len(low_bboxes) > 0 and len(unmatched_tracks) > 0:
            unmatched_low_tracks = [self.tracks[i] for i in unmatched_tracks]
            _, unmatched_low_dets = self._associate_detections(
                low_bboxes, low_confidences, low_class_ids, unmatched_low_tracks
            )
        
        # Create new tracks for unmatched high confidence detections
        for det_idx in unmatched_high_dets:
            self._create_track(
                high_bboxes[det_idx],
                high_confidences[det_idx],
                high_class_ids[det_idx]
            )
        
        # Remove lost tracks
        self.tracks = [
            track for track in self.tracks
            if track.time_since_update <= self.track_buffer
        ]
        
        # Predict for unmatched tracks
        for track in self.tracks:
            if track.time_since_update > 0:
                track.predict()
        
        # Return active tracks (recently updated)
        active_tracks = [
            track for track in self.tracks
            if track.time_since_update == 0 and track.hits >= 1
        ]
        
        return active_tracks
    
    def _associate_detections(
        self,
        bboxes: np.ndarray,
        confidences: np.ndarray,
        class_ids: np.ndarray,
        tracks: List[Track]
    ) -> Tuple[List[int], List[int]]:
        """
        Associate detections with tracks using IOU matching.
        
        Returns:
            Tuple of (unmatched_track_indices, unmatched_detection_indices)
        """
        if len(tracks) == 0 or len(bboxes) == 0:
            return list(range(len(tracks))), list(range(len(bboxes)))
        
        # Compute IOU matrix
        iou_matrix = self._compute_iou_matrix(
            bboxes,
            np.array([track.bbox for track in tracks])
        )
        
        # Match using greedy assignment
        matched_tracks = set()
        matched_dets = set()
        
        # Sort by IOU (highest first)
        matches = []
        for track_idx in range(len(tracks)):
            for det_idx in range(len(bboxes)):
                if iou_matrix[det_idx, track_idx] >= self.match_thresh:
                    matches.append((iou_matrix[det_idx, track_idx], track_idx, det_idx))
        
        matches.sort(reverse=True, key=lambda x: x[0])
        
        # Assign matches
        for _, track_idx, det_idx in matches:
            if track_idx not in matched_tracks and det_idx not in matched_dets:
                # Allow matching even if class is "unknown" (class_id not in VEHICLE_CLASS_NAMES)
                # This prevents creating new tracks when detector temporarily loses class confidence
                track_class = tracks[track_idx].class_id
                det_class = class_ids[det_idx]
                
                # Match if:
                # 1. Classes are the same, OR
                # 2. Detection class is unknown (not a vehicle class), keep track's original class
                if track_class == det_class or det_class not in [2, 3, 5, 7]:
                    tracks[track_idx].update(bboxes[det_idx], confidences[det_idx])
                    # Keep original class, don't update to unknown
                    matched_tracks.add(track_idx)
                    matched_dets.add(det_idx)
        
        unmatched_tracks = [i for i in range(len(tracks)) if i not in matched_tracks]
        unmatched_dets = [i for i in range(len(bboxes)) if i not in matched_dets]
        
        return unmatched_tracks, unmatched_dets
    
    def _compute_iou_matrix(
        self,
        bboxes1: np.ndarray,
        bboxes2: np.ndarray
    ) -> np.ndarray:
        """
        Compute IOU matrix between two sets of bounding boxes.
        
        Args:
            bboxes1: Array of shape (N, 4)
            bboxes2: Array of shape (M, 4)
            
        Returns:
            IOU matrix of shape (N, M)
        """
        if len(bboxes1) == 0 or len(bboxes2) == 0:
            return np.zeros((len(bboxes1), len(bboxes2)))
        
        # Compute areas
        area1 = (bboxes1[:, 2] - bboxes1[:, 0]) * (bboxes1[:, 3] - bboxes1[:, 1])
        area2 = (bboxes2[:, 2] - bboxes2[:, 0]) * (bboxes2[:, 3] - bboxes2[:, 1])
        
        # Compute intersection
        lt = np.maximum(bboxes1[:, None, :2], bboxes2[None, :, :2])  # (N, M, 2)
        rb = np.minimum(bboxes1[:, None, 2:], bboxes2[None, :, 2:])  # (N, M, 2)
        wh = np.maximum(0, rb - lt)  # (N, M, 2)
        intersection = wh[:, :, 0] * wh[:, :, 1]  # (N, M)
        
        # Compute union
        union = area1[:, None] + area2[None, :] - intersection
        
        # Compute IOU
        iou = intersection / np.maximum(union, 1e-6)
        
        return iou
    
    def _create_track(
        self,
        bbox: np.ndarray,
        confidence: float,
        class_id: int
    ) -> Track:
        """Create a new track."""
        center = np.array([
            (bbox[0] + bbox[2]) / 2,
            (bbox[1] + bbox[3]) / 2
        ])
        
        track = Track(
            track_id=self.next_id,
            bbox=bbox,
            confidence=confidence,
            class_id=class_id,
            center=center,
            hits=1,
            time_since_update=0
        )
        
        self.tracks.append(track)
        self.next_id += 1
        
        return track
    
    def reset(self):
        """Reset tracker state."""
        self.tracks = []
        self.next_id = 1
        self.frame_count = 0
        logger.info("Tracker reset")
