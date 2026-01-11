"""
Vehicle Speed Estimation System

A production-quality vision-based vehicle speed estimation system using
YOLO detection, multi-object tracking, and physics-based speed calculation.
"""

__version__ = "1.0.0"
__author__ = "Vehicle Speed Estimation Team"

from .detector import VehicleDetector
from .tracker import VehicleTracker
from .calibration import Calibrator
from .speed_estimator import SpeedEstimator
from .visualizer import Visualizer
from .config import Config

__all__ = [
    "VehicleDetector",
    "VehicleTracker",
    "Calibrator",
    "SpeedEstimator",
    "Visualizer",
    "Config",
]
