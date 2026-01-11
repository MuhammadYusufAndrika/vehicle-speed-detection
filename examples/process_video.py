"""
Example: Process video with speed estimation
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import Config
from src.pipeline import VideoPipeline
import logging


def main():
    """Process video example."""
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Paths
    input_video = input("Enter path to input video: ")
    output_video = "output/processed_video.mp4"
    config_path = "../config.yaml"
    
    if not os.path.exists(input_video):
        print(f"Error: Video file not found: {input_video}")
        return
    
    # Load configuration
    if os.path.exists(config_path):
        config = Config.from_yaml(config_path)
        print(f"Loaded configuration from {config_path}")
    else:
        print(f"Using default configuration")
        config = Config()
    
    # Enable data logging
    config.logging.enable_csv_logging = True
    config.logging.csv_output_path = "output/speed_data.csv"
    
    # Create output directory
    os.makedirs("output", exist_ok=True)
    
    # Initialize pipeline
    print("\nInitializing pipeline...")
    pipeline = VideoPipeline(config)
    
    # Process video
    print(f"\nProcessing video: {input_video}")
    print("Press 'q' to stop processing\n")
    
    try:
        stats = pipeline.process_video(
            input_path=input_video,
            output_path=output_video,
            display=True  # Show video during processing
        )
        
        print("\n=== Processing Complete ===")
        print(f"Output video: {stats['output_path']}")
        print(f"Frames processed: {stats['total_frames']}")
        print(f"Processing time: {stats['elapsed_time']:.2f}s")
        print(f"Processing FPS: {stats['processing_fps']:.2f}")
        print(f"\nSpeed data saved to: {config.logging.csv_output_path}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
