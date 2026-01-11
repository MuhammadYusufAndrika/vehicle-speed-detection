"""
Configuration management for vehicle speed estimation system.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import yaml


@dataclass
class DetectionConfig:
    """YOLO detection configuration."""
    model: str = "yolov8n.pt"
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.45
    device: str = "cuda"
    vehicle_classes: List[str] = field(default_factory=lambda: ["car", "motorcycle", "bus", "truck"])


@dataclass
class TrackingConfig:
    """Multi-object tracking configuration."""
    track_thresh: float = 0.5
    track_buffer: int = 30
    match_thresh: float = 0.8
    min_box_area: int = 100


@dataclass
class CalibrationConfig:
    """Calibration configuration."""
    method: str = "manual"
    pixels_per_meter: float = 10.0
    reference_distance_meters: float = 10.0
    reference_distance_pixels: float = 100.0
    homography_matrix: Optional[List[List[float]]] = None


@dataclass
class SpeedEstimationConfig:
    """Speed estimation configuration."""
    smoothing_window: int = 5
    min_speed_kmh: float = 0.0
    max_speed_kmh: float = 200.0
    min_displacement_pixels: float = 2.0


@dataclass
class VisualizationConfig:
    """Visualization configuration."""
    show_bounding_boxes: bool = True
    show_vehicle_id: bool = True
    show_vehicle_class: bool = True
    show_speed: bool = True
    show_trajectory: bool = True
    trajectory_length: int = 30
    font_scale: float = 0.6
    font_thickness: int = 2
    box_thickness: int = 2
    speed_colors: Dict[str, List[int]] = field(default_factory=lambda: {
        "low": [0, 255, 0],
        "medium": [0, 255, 255],
        "high": [0, 0, 255]
    })
    speed_thresholds: Dict[str, float] = field(default_factory=lambda: {
        "low": 40,
        "high": 80
    })


@dataclass
class VideoConfig:
    """Video processing configuration."""
    skip_frames: int = 0
    output_fps: Optional[float] = None
    output_codec: str = "mp4v"


@dataclass
class LoggingConfig:
    """Logging configuration."""
    enable_csv_logging: bool = True
    csv_output_path: str = "output/speed_data.csv"
    log_interval_frames: int = 1
    console_log_level: str = "INFO"


@dataclass
class Config:
    """Main configuration class."""
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    speed_estimation: SpeedEstimationConfig = field(default_factory=SpeedEstimationConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        """
        Load configuration from YAML file.
        
        Args:
            yaml_path: Path to YAML configuration file
            
        Returns:
            Config object
        """
        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
        
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return cls.from_dict(config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """
        Create Config from dictionary.
        
        Args:
            config_dict: Configuration dictionary
            
        Returns:
            Config object
        """
        return cls(
            detection=DetectionConfig(**config_dict.get("detection", {})),
            tracking=TrackingConfig(**config_dict.get("tracking", {})),
            calibration=CalibrationConfig(**config_dict.get("calibration", {})),
            speed_estimation=SpeedEstimationConfig(**config_dict.get("speed_estimation", {})),
            visualization=VisualizationConfig(**config_dict.get("visualization", {})),
            video=VideoConfig(**config_dict.get("video", {})),
            logging=LoggingConfig(**config_dict.get("logging", {}))
        )
    
    def to_yaml(self, yaml_path: str) -> None:
        """
        Save configuration to YAML file.
        
        Args:
            yaml_path: Path to save YAML configuration
        """
        # Convert to dict and ensure all values are native Python types
        def convert_to_native(obj):
            """Convert numpy types and other objects to native Python types."""
            if hasattr(obj, 'item'):  # NumPy scalar
                return obj.item()
            elif isinstance(obj, dict):
                return {k: convert_to_native(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            else:
                return obj
        
        config_dict = {
            "detection": convert_to_native(self.detection.__dict__),
            "tracking": convert_to_native(self.tracking.__dict__),
            "calibration": convert_to_native(self.calibration.__dict__),
            "speed_estimation": convert_to_native(self.speed_estimation.__dict__),
            "visualization": convert_to_native(self.visualization.__dict__),
            "video": convert_to_native(self.video.__dict__),
            "logging": convert_to_native(self.logging.__dict__)
        }
        
        
        # Create directory only if path contains a directory
        dir_path = os.path.dirname(yaml_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        
        with open(yaml_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
    
    def validate(self) -> None:
        """Validate configuration parameters."""
        # Validate detection
        assert 0 < self.detection.confidence_threshold <= 1, "Confidence threshold must be in (0, 1]"
        assert 0 < self.detection.iou_threshold <= 1, "IOU threshold must be in (0, 1]"
        assert self.detection.device in ["cuda", "cpu", "mps"], "Device must be cuda, cpu, or mps"
        
        # Validate tracking
        assert self.tracking.track_thresh > 0, "Track threshold must be positive"
        assert self.tracking.track_buffer > 0, "Track buffer must be positive"
        assert 0 < self.tracking.match_thresh <= 1, "Match threshold must be in (0, 1]"
        
        # Validate calibration
        assert self.calibration.method in ["manual", "homography"], "Method must be manual or homography"
        assert self.calibration.pixels_per_meter > 0, "Pixels per meter must be positive"
        
        # Validate speed estimation
        assert self.speed_estimation.smoothing_window > 0, "Smoothing window must be positive"
        assert self.speed_estimation.min_speed_kmh >= 0, "Min speed must be non-negative"
        assert self.speed_estimation.max_speed_kmh > self.speed_estimation.min_speed_kmh, \
            "Max speed must be greater than min speed"
