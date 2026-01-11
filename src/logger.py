"""
Data logging module for speed data export.
"""

import pandas as pd
import os
from typing import Dict, List
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class SpeedLogger:
    """
    Logs vehicle speed data to CSV for analysis.
    """
    
    def __init__(
        self,
        output_path: str = "output/speed_data.csv",
        log_interval_frames: int = 1
    ):
        """
        Initialize speed logger.
        
        Args:
            output_path: Path to output CSV file
            log_interval_frames: Log every N frames
        """
        self.output_path = output_path
        self.log_interval_frames = log_interval_frames
        
        # Data buffer
        self.data_buffer: List[Dict] = []
        
        self.frame_count = 0
        
        # Create output directory
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        logger.info(f"SpeedLogger initialized, output: {output_path}")
    
    def log_frame(
        self,
        frame_number: int,
        timestamp: float,
        tracks: List,
        speeds: Dict[int, float],
        class_names: Dict[int, str]
    ):
        """
        Log data for current frame.
        
        Args:
            frame_number: Current frame number
            timestamp: Timestamp in seconds
            tracks: List of Track objects
            speeds: Dictionary mapping track_id to speed
            class_names: Dictionary mapping class_id to class name
        """
        self.frame_count += 1
        
        # Check if we should log this frame
        if self.frame_count % self.log_interval_frames != 0:
            return
        
        # Log each track
        for track in tracks:
            track_id = track.track_id
            speed = speeds.get(track_id, 0.0)
            class_name = class_names.get(track.class_id, "unknown")
            
            data_entry = {
                "frame": frame_number,
                "timestamp": timestamp,
                "track_id": track_id,
                "class": class_name,
                "speed_kmh": speed,
                "position_x": track.center[0],
                "position_y": track.center[1],
                "bbox_x1": track.bbox[0],
                "bbox_y1": track.bbox[1],
                "bbox_x2": track.bbox[2],
                "bbox_y2": track.bbox[3],
                "confidence": track.confidence
            }
            
            self.data_buffer.append(data_entry)
    
    def save(self):
        """Save logged data to CSV file."""
        if not self.data_buffer:
            logger.warning("No data to save")
            return
        
        # Convert to DataFrame
        df = pd.DataFrame(self.data_buffer)
        
        # Save to CSV
        df.to_csv(self.output_path, index=False)
        
        logger.info(f"Saved {len(self.data_buffer)} records to {self.output_path}")
        
        # Print summary statistics
        self._print_summary(df)
    
    def _print_summary(self, df: pd.DataFrame):
        """Print summary statistics."""
        print("\n=== Speed Data Summary ===")
        print(f"Total records: {len(df)}")
        print(f"Unique vehicles: {df['track_id'].nunique()}")
        print(f"\nSpeed statistics (km/h):")
        print(df['speed_kmh'].describe())
        
        print(f"\nVehicle class distribution:")
        print(df['class'].value_counts())
        
        print(f"\nPer-vehicle statistics:")
        vehicle_stats = df.groupby('track_id').agg({
            'speed_kmh': ['mean', 'median', 'max', 'min'],
            'class': 'first'
        }).round(2)
        print(vehicle_stats)
    
    def get_statistics(self) -> Dict:
        """
        Get aggregated statistics.
        
        Returns:
            Dictionary with statistics
        """
        if not self.data_buffer:
            return {}
        
        df = pd.DataFrame(self.data_buffer)
        
        stats = {
            "total_records": len(df),
            "unique_vehicles": df['track_id'].nunique(),
            "mean_speed": df['speed_kmh'].mean(),
            "median_speed": df['speed_kmh'].median(),
            "max_speed": df['speed_kmh'].max(),
            "min_speed": df['speed_kmh'].min(),
            "class_distribution": df['class'].value_counts().to_dict()
        }
        
        return stats
    
    def reset(self):
        """Reset logger state."""
        self.data_buffer.clear()
        self.frame_count = 0
        logger.info("SpeedLogger reset")
