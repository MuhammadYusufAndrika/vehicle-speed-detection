"""
Calibration module for pixel-to-meter conversion.
"""

import numpy as np
import cv2
import json
import os
from typing import Optional, Tuple, List
import logging

logger = logging.getLogger(__name__)


class Calibrator:
    """
    Handles pixel-to-meter calibration for speed estimation.
    
    Supports two methods:
    1. Manual calibration: Simple ratio based on known distance
    2. Homography transformation: Perspective transformation for accurate mapping
    """
    
    def __init__(
        self,
        method: str = "manual",
        pixels_per_meter: float = 10.0,
        homography_matrix: Optional[np.ndarray] = None
    ):
        """
        Initialize calibrator.
        
        Args:
            method: Calibration method ("manual" or "homography")
            pixels_per_meter: Pixels per meter ratio (for manual method)
            homography_matrix: 3x3 homography matrix (for homography method)
        """
        self.method = method
        self.pixels_per_meter = pixels_per_meter
        self.homography_matrix = homography_matrix
        
        if method == "homography" and homography_matrix is None:
            logger.warning("Homography method selected but no matrix provided, falling back to manual")
            self.method = "manual"
        
        logger.info(f"Calibrator initialized with method: {self.method}")
        if self.method == "manual":
            logger.info(f"Pixels per meter: {self.pixels_per_meter}")
    
    def pixels_to_meters(
        self,
        point1: np.ndarray,
        point2: np.ndarray
    ) -> float:
        """
        Convert pixel distance to meters.
        
        Args:
            point1: First point [x, y]
            point2: Second point [x, y]
            
        Returns:
            Distance in meters
        """
        if self.method == "manual":
            return self._manual_conversion(point1, point2)
        else:
            return self._homography_conversion(point1, point2)
    
    def _manual_conversion(
        self,
        point1: np.ndarray,
        point2: np.ndarray
    ) -> float:
        """
        Manual calibration: simple Euclidean distance conversion.
        
        Args:
            point1: First point [x, y]
            point2: Second point [x, y]
            
        Returns:
            Distance in meters
        """
        pixel_distance = np.linalg.norm(point2 - point1)
        meters = pixel_distance / self.pixels_per_meter
        return meters
    
    def _homography_conversion(
        self,
        point1: np.ndarray,
        point2: np.ndarray
    ) -> float:
        """
        Homography-based conversion: transform points to world coordinates.
        
        Args:
            point1: First point [x, y]
            point2: Second point [x, y]
            
        Returns:
            Distance in meters
        """
        # Transform points to world coordinates
        world_point1 = self._transform_point(point1)
        world_point2 = self._transform_point(point2)
        
        # Compute Euclidean distance in world coordinates
        distance = np.linalg.norm(world_point2 - world_point1)
        return distance
    
    def _transform_point(self, point: np.ndarray) -> np.ndarray:
        """
        Transform a point using homography matrix.
        
        Args:
            point: Point in image coordinates [x, y]
            
        Returns:
            Point in world coordinates [x, y]
        """
        # Convert to homogeneous coordinates
        point_h = np.array([point[0], point[1], 1.0])
        
        # Apply homography
        transformed = self.homography_matrix @ point_h
        
        # Convert back to Cartesian coordinates
        transformed = transformed / transformed[2]
        
        return transformed[:2]
    
    @classmethod
    def from_manual_calibration(
        cls,
        reference_distance_meters: float,
        reference_distance_pixels: float
    ) -> "Calibrator":
        """
        Create calibrator from manual calibration.
        
        Args:
            reference_distance_meters: Known distance in meters
            reference_distance_pixels: Corresponding distance in pixels
            
        Returns:
            Calibrator instance
        """
        pixels_per_meter = reference_distance_pixels / reference_distance_meters
        logger.info(f"Manual calibration: {pixels_per_meter:.2f} pixels/meter")
        return cls(method="manual", pixels_per_meter=pixels_per_meter)
    
    @classmethod
    def from_homography(
        cls,
        src_points: np.ndarray,
        dst_points: np.ndarray
    ) -> "Calibrator":
        """
        Create calibrator from homography transformation.
        
        Args:
            src_points: Source points in image (Nx2 array, minimum 4 points)
            dst_points: Destination points in world coordinates (Nx2 array)
            
        Returns:
            Calibrator instance
        """
        if len(src_points) < 4 or len(dst_points) < 4:
            raise ValueError("At least 4 point correspondences required for homography")
        
        # Compute homography matrix
        homography_matrix, _ = cv2.findHomography(src_points, dst_points)
        
        logger.info("Homography calibration computed")
        return cls(method="homography", homography_matrix=homography_matrix)
    
    @classmethod
    def interactive_calibration(cls, frame: np.ndarray) -> "Calibrator":
        """
        Interactive calibration using OpenCV GUI.
        
        User clicks two points representing a known distance.
        
        Args:
            frame: Reference frame for calibration
            
        Returns:
            Calibrator instance
        """
        print("\n=== Interactive Calibration ===")
        print("Instructions:")
        print("1. Click two points representing a known distance")
        print("2. Press any key when done")
        print("3. Enter the real-world distance in meters")
        
        # Resize frame to fit laptop screen if needed
        display_frame = frame.copy()
        max_height = 720
        max_width = 1280
        
        h, w = display_frame.shape[:2]
        scale = 1.0
        
        if h > max_height or w > max_width:
            scale_h = max_height / h
            scale_w = max_width / w
            scale = min(scale_h, scale_w)
            
            new_w = int(w * scale)
            new_h = int(h * scale)
            display_frame = cv2.resize(display_frame, (new_w, new_h))
            print(f"\nResized display from {w}x{h} to {new_w}x{new_h} to fit screen")
        
        points = []
        
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
                # Store original coordinates (scaled back)
                original_x = int(x / scale)
                original_y = int(y / scale)
                points.append((original_x, original_y))
                
                # Draw on display frame
                cv2.circle(frame_copy, (x, y), 5, (0, 255, 0), -1)
                if len(points) == 2:
                    # Calculate display coordinates for second point
                    display_x1 = int(points[0][0] * scale)
                    display_y1 = int(points[0][1] * scale)
                    cv2.line(frame_copy, (display_x1, display_y1), (x, y), (0, 255, 0), 2)
                cv2.imshow("Calibration", frame_copy)
        
        frame_copy = display_frame.copy()
        cv2.imshow("Calibration", frame_copy)
        cv2.setMouseCallback("Calibration", mouse_callback)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        if len(points) != 2:
            raise ValueError("Two points required for calibration")
        
        # Calculate pixel distance using original coordinates
        pixel_distance = np.linalg.norm(
            np.array(points[1]) - np.array(points[0])
        )
        
        # Get real-world distance from user
        real_distance = float(input("Enter the real-world distance in meters: "))
        
        return cls.from_manual_calibration(real_distance, pixel_distance)
    
    def save(self, filepath: str) -> None:
        """
        Save calibration to JSON file.
        
        Args:
            filepath: Path to save calibration data
        """
        data = {
            "method": self.method,
            "pixels_per_meter": self.pixels_per_meter,
            "homography_matrix": self.homography_matrix.tolist() if self.homography_matrix is not None else None
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Calibration saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> "Calibrator":
        """
        Load calibration from JSON file.
        
        Args:
            filepath: Path to calibration file
            
        Returns:
            Calibrator instance
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        homography_matrix = None
        if data["homography_matrix"] is not None:
            homography_matrix = np.array(data["homography_matrix"])
        
        logger.info(f"Calibration loaded from {filepath}")
        return cls(
            method=data["method"],
            pixels_per_meter=data["pixels_per_meter"],
            homography_matrix=homography_matrix
        )
