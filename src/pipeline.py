"""
Main video processing pipeline.
"""

import cv2
import numpy as np
from typing import Optional, Dict
import logging
import time

from .detector import VehicleDetector
from .tracker import VehicleTracker
from .calibration import Calibrator
from .speed_estimator import SpeedEstimator
from .visualizer import Visualizer
from .logger import SpeedLogger
from .config import Config

logger = logging.getLogger(__name__)


class VideoPipeline:
    """
    Complete video processing pipeline for vehicle speed estimation.
    
    Orchestrates detection, tracking, speed estimation, and visualization.
    """
    
    def __init__(self, config: Config):
        """
        Initialize pipeline with configuration.
        
        Args:
            config: Configuration object
        """
        self.config = config
        
        # Initialize components
        logger.info("Initializing pipeline components...")
        
        # Detector
        self.detector = VehicleDetector(
            model_path=config.detection.model,
            confidence_threshold=config.detection.confidence_threshold,
            iou_threshold=config.detection.iou_threshold,
            device=config.detection.device,
            vehicle_classes=config.detection.vehicle_classes
        )
        
        # Tracker
        self.tracker = VehicleTracker(
            track_thresh=config.tracking.track_thresh,
            track_buffer=config.tracking.track_buffer,
            match_thresh=config.tracking.match_thresh,
            min_box_area=config.tracking.min_box_area
        )
        
        # Calibrator
        if config.calibration.method == "manual":
            self.calibrator = Calibrator(
                method="manual",
                pixels_per_meter=config.calibration.pixels_per_meter
            )
        else:
            homography_matrix = None
            if config.calibration.homography_matrix is not None:
                homography_matrix = np.array(config.calibration.homography_matrix)
            self.calibrator = Calibrator(
                method="homography",
                homography_matrix=homography_matrix
            )
        
        # Speed estimator (will be initialized with video FPS)
        self.speed_estimator: Optional[SpeedEstimator] = None
        
        # Visualizer
        self.visualizer = Visualizer(
            show_bounding_boxes=config.visualization.show_bounding_boxes,
            show_vehicle_id=config.visualization.show_vehicle_id,
            show_vehicle_class=config.visualization.show_vehicle_class,
            show_speed=config.visualization.show_speed,
            show_trajectory=config.visualization.show_trajectory,
            trajectory_length=config.visualization.trajectory_length,
            font_scale=config.visualization.font_scale,
            font_thickness=config.visualization.font_thickness,
            box_thickness=config.visualization.box_thickness,
            speed_colors=config.visualization.speed_colors,
            speed_thresholds=config.visualization.speed_thresholds
        )
        
        # Logger
        self.data_logger: Optional[SpeedLogger] = None
        if config.logging.enable_csv_logging:
            self.data_logger = SpeedLogger(
                output_path=config.logging.csv_output_path,
                log_interval_frames=config.logging.log_interval_frames
            )
        
        logger.info("Pipeline initialized successfully")
    
    def process_video(
        self,
        input_path: str,
        output_path: str,
        display: bool = False
    ) -> Dict:
        """
        Process video file.
        
        Args:
            input_path: Path to input video
            output_path: Path to output video
            display: Whether to display video during processing
            
        Returns:
            Dictionary with processing statistics
        """
        logger.info(f"Processing video: {input_path}")
        
        # Open video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {input_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Video properties: {width}x{height} @ {fps} FPS, {total_frames} frames")
        
        # Initialize speed estimator with video FPS
        self.speed_estimator = SpeedEstimator(
            calibrator=self.calibrator,
            fps=fps,
            smoothing_window=self.config.speed_estimation.smoothing_window,
            min_speed_kmh=self.config.speed_estimation.min_speed_kmh,
            max_speed_kmh=self.config.speed_estimation.max_speed_kmh,
            min_displacement_pixels=self.config.speed_estimation.min_displacement_pixels
        )
        
        # Setup output video writer
        output_fps = self.config.video.output_fps or fps
        fourcc = cv2.VideoWriter_fourcc(*self.config.video.output_codec)
        out = cv2.VideoWriter(output_path, fourcc, output_fps, (width, height))
        
        # Processing loop
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Skip frames if configured
                if self.config.video.skip_frames > 0 and frame_count % (self.config.video.skip_frames + 1) != 0:
                    frame_count += 1
                    continue
                
                # Process frame
                annotated_frame = self._process_frame(frame, frame_count)
                
                # Write to output
                out.write(annotated_frame)
                
                
                # Display if requested
                if display:
                    # Resize frame to fit screen if too large
                    display_frame = annotated_frame
                    max_display_height = 720  # Max height for laptop screens
                    max_display_width = 1280  # Max width for laptop screens
                    
                    h, w = display_frame.shape[:2]
                    if h > max_display_height or w > max_display_width:
                        # Calculate scaling factor to fit screen
                        scale_h = max_display_height / h
                        scale_w = max_display_width / w
                        scale = min(scale_h, scale_w)
                        
                        new_w = int(w * scale)
                        new_h = int(h * scale)
                        display_frame = cv2.resize(display_frame, (new_w, new_h))
                    
                    cv2.imshow("Vehicle Speed Estimation", display_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        logger.info("Processing interrupted by user")
                        break
                
                # Progress update
                frame_count += 1
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    elapsed = time.time() - start_time
                    fps_actual = frame_count / elapsed
                    logger.info(f"Progress: {progress:.1f}% ({frame_count}/{total_frames}) @ {fps_actual:.1f} FPS")
        
        finally:
            # Cleanup
            cap.release()
            out.release()
            if display:
                cv2.destroyAllWindows()
            
            # Save logged data
            if self.data_logger is not None:
                self.data_logger.save()
        
        # Calculate statistics
        elapsed_time = time.time() - start_time
        processing_fps = frame_count / elapsed_time
        
        stats = {
            "total_frames": frame_count,
            "elapsed_time": elapsed_time,
            "processing_fps": processing_fps,
            "input_path": input_path,
            "output_path": output_path
        }
        
        logger.info(f"Processing complete: {frame_count} frames in {elapsed_time:.2f}s ({processing_fps:.2f} FPS)")
        
        return stats
    
    def _process_frame(self, frame: np.ndarray, frame_number: int) -> np.ndarray:
        """
        Process a single frame.
        
        Args:
            frame: Input frame
            frame_number: Frame number
            
        Returns:
            Annotated frame
        """
        # 1. Detect vehicles
        bboxes, confidences, class_ids = self.detector.detect(frame)
        
        # 2. Update tracker
        all_tracks = self.tracker.update(bboxes, confidences, class_ids)
        
        # 3. Filter to only show active tracks (recently updated)
        # This prevents "ghost" boxes from appearing for vehicles that have left
        tracks = [track for track in all_tracks if track.time_since_update == 0]
        
        # 4. Estimate speeds
        speeds = {}
        for track in tracks:
            speed = self.speed_estimator.estimate_speed(track.track_id, track.center)
            if speed is not None:
                speeds[track.track_id] = speed
        
        # Update frame counter
        self.speed_estimator.update_frame()
        
        # Cleanup old tracks
        active_track_ids = {track.track_id for track in tracks}
        self.speed_estimator.cleanup_old_tracks(active_track_ids)
        
        # 5. Create class name mapping
        class_names = {class_id: self.detector.get_class_name(class_id) for class_id in class_ids}
        
        # 6. Visualize
        annotated_frame = self.visualizer.annotate_frame(frame, tracks, speeds, class_names)
        
        # 7. Log data
        if self.data_logger is not None:
            timestamp = frame_number / self.speed_estimator.fps
            self.data_logger.log_frame(frame_number, timestamp, tracks, speeds, class_names)
        
        return annotated_frame
    
    def reset(self):
        """Reset pipeline state."""
        self.tracker.reset()
        if self.speed_estimator is not None:
            self.speed_estimator.reset()
        self.visualizer.reset()
        if self.data_logger is not None:
            self.data_logger.reset()
        logger.info("Pipeline reset")
