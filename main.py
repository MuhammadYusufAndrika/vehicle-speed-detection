"""
Main application for vehicle speed estimation.
"""

import argparse
import logging
import sys
import os
from pathlib import Path

from src.config import Config
from src.pipeline import VideoPipeline
from src.calibration import Calibrator
import cv2


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )


def calibrate_interactive(video_path: str, config_path: str):
    """
    Interactive calibration mode.
    
    Args:
        video_path: Path to video file for calibration
        config_path: Path to save calibration config
    """
    print("\n=== Interactive Calibration Mode ===\n")
    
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
    try:
        calibrator = Calibrator.interactive_calibration(frame)
        
        # Load existing config or create new
        if os.path.exists(config_path):
            config = Config.from_yaml(config_path)
        else:
            config = Config()
        
        # Update calibration settings
        config.calibration.method = calibrator.method
        config.calibration.pixels_per_meter = calibrator.pixels_per_meter
        
        # Save config
        config.to_yaml(config_path)
        
        print(f"\n✓ Calibration saved to {config_path}")
        print(f"  Method: {calibrator.method}")
        print(f"  Pixels per meter: {calibrator.pixels_per_meter:.2f}")
        
    except Exception as e:
        print(f"Error during calibration: {e}")


def process_video(
    input_path: str,
    output_path: str,
    config_path: str,
    display: bool = False
):
    """
    Process video file.
    
    Args:
        input_path: Input video path
        output_path: Output video path
        config_path: Configuration file path
        display: Whether to display video during processing
    """
    logger = logging.getLogger(__name__)
    
    # Load configuration
    if os.path.exists(config_path):
        config = Config.from_yaml(config_path)
        logger.info(f"Loaded configuration from {config_path}")
    else:
        logger.warning(f"Configuration file not found: {config_path}, using defaults")
        config = Config()
    
    # Validate configuration
    try:
        config.validate()
    except AssertionError as e:
        logger.error(f"Invalid configuration: {e}")
        return
    
    # Create output directory
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Initialize pipeline
    pipeline = VideoPipeline(config)
    
    # Process video
    try:
        stats = pipeline.process_video(input_path, output_path, display=display)
        
        print("\n=== Processing Complete ===")
        print(f"Input: {stats['input_path']}")
        print(f"Output: {stats['output_path']}")
        print(f"Frames processed: {stats['total_frames']}")
        print(f"Processing time: {stats['elapsed_time']:.2f}s")
        print(f"Processing FPS: {stats['processing_fps']:.2f}")
        
        if config.logging.enable_csv_logging:
            print(f"\nSpeed data logged to: {config.logging.csv_output_path}")
        
    except Exception as e:
        logger.error(f"Error processing video: {e}", exc_info=True)
        raise


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Vehicle Speed Estimation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive calibration
  python main.py --calibrate --input video.mp4 --config config.yaml
  
  # Process video with default config
  python main.py --input video.mp4 --output output.mp4
  
  # Process with custom config and display
  python main.py --input video.mp4 --output output.mp4 --config custom.yaml --display
  
  # Enable data logging
  python main.py --input video.mp4 --output output.mp4 --log-data
        """
    )
    
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input video path"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="output/output.mp4",
        help="Output video path (default: output/output.mp4)"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Configuration file path (default: config.yaml)"
    )
    
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run interactive calibration mode"
    )
    
    parser.add_argument(
        "--display",
        action="store_true",
        help="Display video during processing"
    )
    
    parser.add_argument(
        "--log-data",
        action="store_true",
        help="Enable CSV data logging"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Calibration mode
    if args.calibrate:
        calibrate_interactive(args.input, args.config)
        return
    
    # Process video mode
    process_video(
        input_path=args.input,
        output_path=args.output,
        config_path=args.config,
        display=args.display
    )


if __name__ == "__main__":
    main()
