"""
Data logging module for speed data export.
"""

import pandas as pd
import os
from typing import Dict, List
from datetime import datetime
from collections import defaultdict
import logging
import numpy as np

logger = logging.getLogger(__name__)


class SpeedLogger:
    """
    Logs vehicle speed data to CSV for analysis.
    Uses per-vehicle summary instead of per-frame logging.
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
            log_interval_frames: Ignored (kept for compatibility)
        """
        self.output_path = output_path
        
        # Per-vehicle data tracking
        self.vehicle_data: Dict[int, Dict] = defaultdict(lambda: {
            'speeds': [],
            'class': 'unknown',
            'first_frame': None,
            'last_frame': None,
            'first_timestamp': None,
            'last_timestamp': None,
            'positions': []
        })
        
        # Create output directory
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        logger.info(f"SpeedLogger initialized (summary mode), output: {output_path}")
    
    def log_frame(
        self,
        frame_number: int,
        timestamp: float,
        tracks: List,
        speeds: Dict[int, float],
        class_names: Dict[int, str]
    ):
        """
        Track data for current frame (accumulates for summary).
        
        Args:
            frame_number: Current frame number
            timestamp: Timestamp in seconds
            tracks: List of Track objects
            speeds: Dictionary mapping track_id to speed
            class_names: Dictionary mapping class_id to class name
        """
        # Update data for each active vehicle
        for track in tracks:
            track_id = track.track_id
            speed = speeds.get(track_id, 0.0)
            class_name = class_names.get(track.class_id, "unknown")
            
            vehicle = self.vehicle_data[track_id]
            
            # Record speed (only if moving)
            if speed > 0:
                vehicle['speeds'].append(speed)
            
            # Update class (keep first non-unknown class)
            if vehicle['class'] == 'unknown' and class_name != 'unknown':
                vehicle['class'] = class_name
            
            # Track frame range
            if vehicle['first_frame'] is None:
                vehicle['first_frame'] = frame_number
                vehicle['first_timestamp'] = timestamp
            vehicle['last_frame'] = frame_number
            vehicle['last_timestamp'] = timestamp
            
            # Track positions
            vehicle['positions'].append((track.center[0], track.center[1]))
    
    def save(self):
        """Save summary data to CSV file."""
        if not self.vehicle_data:
            logger.warning("No data to save")
            return
        
        # Build summary records
        summary_records = []
        
        for track_id, data in self.vehicle_data.items():
            if not data['speeds']:  # Skip vehicles with no speed data
                continue
            
            # Calculate statistics
            speeds = data['speeds']
            mean_speed = sum(speeds) / len(speeds)
            max_speed = max(speeds)
            min_speed = min(speeds)
            median_speed = sorted(speeds)[len(speeds) // 2]
            
            # Calculate time in scene
            time_in_scene = data['last_timestamp'] - data['first_timestamp']
            
            # Calculate distance traveled (approximate)
            positions = data['positions']
            if len(positions) > 1:
                total_distance = sum(
                    np.linalg.norm(np.array(positions[i+1]) - np.array(positions[i]))
                    for i in range(len(positions) - 1)
                )
            else:
                total_distance = 0
            
            summary_records.append({
                'vehicle_id': track_id,
                'class': data['class'],
                'mean_speed_kmh': round(mean_speed, 2),
                'max_speed_kmh': round(max_speed, 2),
                'min_speed_kmh': round(min_speed, 2),
                'median_speed_kmh': round(median_speed, 2),
                'time_in_scene_sec': round(time_in_scene, 2),
                'first_seen_frame': data['first_frame'],
                'last_seen_frame': data['last_frame'],
                'total_frames': data['last_frame'] - data['first_frame'] + 1,
                'distance_pixels': round(total_distance, 2)
            })
        
        # Sort by vehicle ID
        summary_records.sort(key=lambda x: x['vehicle_id'])
        
        # Convert to DataFrame
        df = pd.DataFrame(summary_records)
        
        # Save to CSV
        df.to_csv(self.output_path, index=False)
        
        logger.info(f"Saved {len(summary_records)} vehicle summaries to {self.output_path}")
        
        # Print summary statistics
        self._print_summary(df)
    
    def _print_summary(self, df: pd.DataFrame):
        """Print summary statistics."""
        print("\n=== Vehicle Speed Summary ===")
        print(f"Total vehicles tracked: {len(df)}")
        print(f"\nOverall speed statistics (km/h):")
        print(f"  Mean: {df['mean_speed_kmh'].mean():.2f}")
        print(f"  Max: {df['max_speed_kmh'].max():.2f}")
        print(f"  Min: {df['min_speed_kmh'].min():.2f}")
        
        print(f"\nVehicle class distribution:")
        print(df['class'].value_counts())
        
        print(f"\nTop 10 fastest vehicles:")
        print(df.nlargest(10, 'max_speed_kmh')[['vehicle_id', 'class', 'max_speed_kmh', 'mean_speed_kmh']])
    
    def get_statistics(self) -> Dict:
        """
        Get aggregated statistics.
        
        Returns:
            Dictionary with statistics
        """
        if not self.vehicle_data:
            return {}
        
        # Calculate from vehicle data
        all_speeds = []
        for data in self.vehicle_data.values():
            all_speeds.extend(data['speeds'])
        
        if not all_speeds:
            return {}
        
        stats = {
            "total_vehicles": len(self.vehicle_data),
            "mean_speed": sum(all_speeds) / len(all_speeds),
            "max_speed": max(all_speeds),
            "min_speed": min(all_speeds)
        }
        
        return stats
    
    def reset(self):
        """Reset logger state."""
        self.vehicle_data.clear()
        logger.info("SpeedLogger reset")

