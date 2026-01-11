"""
Example: Interactive calibration
"""

import cv2
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.calibration import Calibrator
from src.config import Config


def main():
    """Run interactive calibration example."""
    
    # Video path (update this to your video file)
    video_path = input("Enter path to video file: ")
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return
    
    # Open video and get first frame
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Failed to open video {video_path}")
        return
    
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("Error: Failed to read first frame")
        return
    
    # Run interactive calibration
    print("\n=== Interactive Calibration ===")
    print("Click two points representing a known distance")
    print("Press any key when done")
    
    try:
        calibrator = Calibrator.interactive_calibration(frame)
        
        # Load or create config
        config_path = "../config.yaml"
        if os.path.exists(config_path):
            config = Config.from_yaml(config_path)
        else:
            config = Config()
        
        # Update calibration
        config.calibration.method = calibrator.method
        config.calibration.pixels_per_meter = calibrator.pixels_per_meter
        
        # Save config
        config.to_yaml(config_path)
        
        print(f"\n✓ Calibration saved to {config_path}")
        print(f"  Pixels per meter: {calibrator.pixels_per_meter:.2f}")
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
