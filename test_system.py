"""
Test script to verify system components.
"""

import sys
import os
import numpy as np
import cv2

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.config import Config
from src.detector import VehicleDetector
from src.tracker import VehicleTracker
from src.calibration import Calibrator
from src.speed_estimator import SpeedEstimator
from src.visualizer import Visualizer
from src.logger import SpeedLogger


def test_config():
    """Test configuration loading."""
    print("Testing configuration...")
    
    # Test default config
    config = Config()
    config.validate()
    print("  ✓ Default configuration valid")
    
    # Test YAML loading
    config_path = "config.yaml"
    if os.path.exists(config_path):
        config = Config.from_yaml(config_path)
        config.validate()
        print(f"  ✓ Loaded configuration from {config_path}")
    
    return config


def test_detector():
    """Test vehicle detector."""
    print("\nTesting vehicle detector...")
    
    try:
        detector = VehicleDetector(
            model_path="yolov8n.pt",
            confidence_threshold=0.5,
            device="cpu"  # Use CPU for testing
        )
        print("  ✓ Detector initialized")
        
        # Test with dummy frame
        dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
        bboxes, confidences, class_ids = detector.detect(dummy_frame)
        print(f"  ✓ Detection works (found {len(bboxes)} objects in dummy frame)")
        
        return True
    except Exception as e:
        print(f"  ✗ Detector failed: {e}")
        return False


def test_tracker():
    """Test vehicle tracker."""
    print("\nTesting vehicle tracker...")
    
    try:
        tracker = VehicleTracker()
        print("  ✓ Tracker initialized")
        
        # Test with dummy detections
        bboxes = np.array([[100, 100, 200, 200], [300, 300, 400, 400]])
        confidences = np.array([0.9, 0.8])
        class_ids = np.array([2, 2])  # car class
        
        tracks = tracker.update(bboxes, confidences, class_ids)
        print(f"  ✓ Tracking works (created {len(tracks)} tracks)")
        
        return True
    except Exception as e:
        print(f"  ✗ Tracker failed: {e}")
        return False


def test_calibrator():
    """Test calibrator."""
    print("\nTesting calibrator...")
    
    try:
        # Test manual calibration
        calibrator = Calibrator.from_manual_calibration(
            reference_distance_meters=10.0,
            reference_distance_pixels=100.0
        )
        print("  ✓ Manual calibrator initialized")
        
        # Test conversion
        point1 = np.array([0, 0])
        point2 = np.array([100, 0])
        distance = calibrator.pixels_to_meters(point1, point2)
        print(f"  ✓ Pixel-to-meter conversion works ({distance:.2f} meters)")
        
        return True
    except Exception as e:
        print(f"  ✗ Calibrator failed: {e}")
        return False


def test_speed_estimator():
    """Test speed estimator."""
    print("\nTesting speed estimator...")
    
    try:
        calibrator = Calibrator.from_manual_calibration(10.0, 100.0)
        estimator = SpeedEstimator(
            calibrator=calibrator,
            fps=30.0,
            smoothing_window=5
        )
        print("  ✓ Speed estimator initialized")
        
        # Test speed calculation
        track_id = 1
        center1 = np.array([100, 100])
        center2 = np.array([150, 100])
        
        estimator.estimate_speed(track_id, center1)
        estimator.update_frame()
        speed = estimator.estimate_speed(track_id, center2)
        estimator.update_frame()
        
        print(f"  ✓ Speed estimation works (speed: {speed:.2f} km/h if not None)")
        
        return True
    except Exception as e:
        print(f"  ✗ Speed estimator failed: {e}")
        return False


def test_visualizer():
    """Test visualizer."""
    print("\nTesting visualizer...")
    
    try:
        visualizer = Visualizer()
        print("  ✓ Visualizer initialized")
        
        # Test with dummy data
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        tracks = []
        speeds = {}
        class_names = {}
        
        annotated = visualizer.annotate_frame(frame, tracks, speeds, class_names)
        print(f"  ✓ Visualization works (output shape: {annotated.shape})")
        
        return True
    except Exception as e:
        print(f"  ✗ Visualizer failed: {e}")
        return False


def test_logger():
    """Test data logger."""
    print("\nTesting data logger...")
    
    try:
        logger = SpeedLogger(output_path="test_output/test_data.csv")
        print("  ✓ Logger initialized")
        
        # Test logging
        tracks = []
        speeds = {}
        class_names = {}
        
        logger.log_frame(0, 0.0, tracks, speeds, class_names)
        print("  ✓ Logging works")
        
        # Cleanup
        if os.path.exists("test_output/test_data.csv"):
            os.remove("test_output/test_data.csv")
            os.rmdir("test_output")
        
        return True
    except Exception as e:
        print(f"  ✗ Logger failed: {e}")
        return False


def test_imports():
    """Test all imports."""
    print("\nTesting imports...")
    
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__}")
        print(f"    CUDA available: {torch.cuda.is_available()}")
        
        import cv2
        print(f"  ✓ OpenCV {cv2.__version__}")
        
        import numpy
        print(f"  ✓ NumPy {numpy.__version__}")
        
        import pandas
        print(f"  ✓ Pandas {pandas.__version__}")
        
        from ultralytics import YOLO
        print(f"  ✓ Ultralytics YOLO")
        
        return True
    except Exception as e:
        print(f"  ✗ Import failed: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("Vehicle Speed Estimation System - Component Tests")
    print("=" * 60)
    
    results = {}
    
    # Run tests
    results["imports"] = test_imports()
    results["config"] = test_config()
    results["detector"] = test_detector()
    results["tracker"] = test_tracker()
    results["calibrator"] = test_calibrator()
    results["speed_estimator"] = test_speed_estimator()
    results["visualizer"] = test_visualizer()
    results["logger"] = test_logger()
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{test_name:20s}: {status}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! System is ready to use.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
