# Vehicle Speed Estimation System

A production-quality vision-based vehicle speed estimation system using YOLO detection, multi-object tracking, and physics-based speed calculation from static traffic camera footage.

## Features

- **Vehicle Detection**: YOLOv8-based detection for cars, motorcycles, buses, and trucks
- **Multi-Object Tracking**: ByteTrack algorithm for stable vehicle tracking across frames
- **Speed Estimation**: Physics-based calculation (v = d/t) with moving average smoothing
- **Calibration**: Manual and homography-based pixel-to-meter conversion
- **Visualization**: Annotated video output with bounding boxes, IDs, classes, and speeds
- **Data Logging**: CSV export for per-vehicle speed analysis
- **Real-time Processing**: Optimized for efficient video processing

## System Architecture

```
┌─────────────┐
│ Input Video │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│ YOLO Detection  │ ──► Detect vehicles (car, motorcycle, bus, truck)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ ByteTrack       │ ──► Maintain stable IDs across frames
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Calibration     │ ──► Convert pixels to meters
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Speed Estimator │ ──► Calculate speed (v = d/t)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Visualizer      │ ──► Annotate frames
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Output Video    │
│ + CSV Data      │
└─────────────────┘
```

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (optional, for faster processing)

### Setup

1. **Clone or download the repository**

```bash
cd vehicle-speed
```

2. **Create virtual environment (recommended)**

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

The first time you run the system, YOLOv8 will automatically download the pretrained model weights.

## Quick Start

### 1. Calibration

Before processing videos, you need to calibrate the system to convert pixel distances to real-world meters.

**Interactive calibration:**

```bash
python main.py --calibrate --input your_video.mp4 --config config.yaml
```

Follow the instructions:

1. Click two points on the video frame representing a known distance
2. Press any key
3. Enter the real-world distance in meters

The calibration will be saved to `config.yaml`.

### 2. Process Video

```bash
python main.py --input your_video.mp4 --output output/result.mp4
```

**With display (to see processing in real-time):**

```bash
python main.py --input your_video.mp4 --output output/result.mp4 --display
```

**With custom configuration:**

```bash
python main.py --input your_video.mp4 --output output/result.mp4 --config custom_config.yaml
```

## Configuration

The system is configured via `config.yaml`. Key parameters:

### Detection Settings

```yaml
detection:
  model: "yolov8n.pt" # Model size: n, s, m, l, x (larger = more accurate but slower)
  confidence_threshold: 0.5
  device: "cuda" # or "cpu"
```

### Calibration Settings

```yaml
calibration:
  method: "manual" # or "homography"
  pixels_per_meter: 10.0 # Updated after calibration
```

### Speed Estimation

```yaml
speed_estimation:
  smoothing_window: 5 # Frames for moving average
  min_speed_kmh: 0.0
  max_speed_kmh: 200.0
```

### Visualization

```yaml
visualization:
  show_speed: true
  show_trajectory: true
  trajectory_length: 30
  speed_colors:
    low: [0, 255, 0] # Green: 0-40 km/h
    medium: [0, 255, 255] # Yellow: 40-80 km/h
    high: [0, 0, 255] # Red: >80 km/h
```

## Usage Examples

### Example 1: Basic Processing

```bash
python main.py --input traffic.mp4 --output output/traffic_analyzed.mp4
```

### Example 2: With Data Logging

```bash
python main.py --input traffic.mp4 --output output/traffic_analyzed.mp4 --log-data
```

This will create `output/speed_data.csv` with per-vehicle speed data.

### Example 3: Using Example Scripts

**Calibration:**

```bash
cd examples
python calibrate_example.py
```

**Video Processing:**

```bash
cd examples
python process_video.py
```

## Output

### Annotated Video

The output video includes:

- Bounding boxes around detected vehicles
- Vehicle IDs (stable across frames)
- Vehicle class (car, motorcycle, bus, truck)
- Speed in km/h with color coding:
  - 🟢 Green: 0-40 km/h
  - 🟡 Yellow: 40-80 km/h
  - 🔴 Red: >80 km/h
- Trajectory trails showing vehicle paths
- Frame statistics (vehicle count)

### CSV Data Log

When logging is enabled, a CSV file is generated with columns:

- `frame`: Frame number
- `timestamp`: Time in seconds
- `track_id`: Unique vehicle ID
- `class`: Vehicle class
- `speed_kmh`: Speed in km/h
- `position_x`, `position_y`: Center coordinates
- `bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2`: Bounding box
- `confidence`: Detection confidence

## Calibration Guide

### Method 1: Manual Calibration (Recommended for Flat Roads)

1. Identify a known distance in your video (e.g., road markings, lane width)
2. Run interactive calibration
3. Click two points representing this distance
4. Enter the real-world distance in meters

**Tips:**

- Use road markings (typically 3-10 meters)
- Choose points in the area where vehicles will be tracked
- For best accuracy, use horizontal distances perpendicular to camera

### Method 2: Homography Transformation (Advanced)

For more accurate calibration with perspective correction:

1. Identify 4+ points with known world coordinates
2. Modify `config.yaml` with homography matrix
3. Use `cv2.findHomography()` to compute transformation

## Performance Optimization

### GPU Acceleration

Ensure CUDA is available for faster processing:

```python
import torch
print(torch.cuda.is_available())  # Should return True
```

### Frame Skipping

For faster processing (lower accuracy):

```yaml
video:
  skip_frames: 1 # Process every 2nd frame
```

### Model Selection

Trade-off between speed and accuracy:

- `yolov8n.pt`: Fastest, good accuracy
- `yolov8s.pt`: Balanced
- `yolov8m.pt`: Better accuracy, slower
- `yolov8l.pt`, `yolov8x.pt`: Best accuracy, slowest

## Troubleshooting

### Issue: Low detection accuracy

**Solution:**

- Lower `confidence_threshold` in config
- Use a larger YOLO model (e.g., yolov8m.pt)
- Ensure good video quality and lighting

### Issue: Unstable tracking (IDs switching)

**Solution:**

- Increase `match_thresh` in tracking config
- Increase `track_buffer` to keep tracks longer
- Reduce occlusions in video

### Issue: Incorrect speed values

**Solution:**

- Verify calibration is accurate
- Check `pixels_per_meter` value
- Ensure camera is static (no movement)
- Increase `smoothing_window` for more stable speeds

### Issue: Slow processing

**Solution:**

- Use GPU (CUDA) instead of CPU
- Use smaller YOLO model (yolov8n.pt)
- Enable frame skipping
- Reduce video resolution

## Project Structure

```
vehicle-speed/
├── src/
│   ├── __init__.py
│   ├── config.py          # Configuration management
│   ├── detector.py        # YOLO vehicle detection
│   ├── tracker.py         # ByteTrack multi-object tracking
│   ├── calibration.py     # Pixel-to-meter calibration
│   ├── speed_estimator.py # Physics-based speed calculation
│   ├── visualizer.py      # Video annotation
│   ├── logger.py          # CSV data logging
│   └── pipeline.py        # Main processing pipeline
├── examples/
│   ├── calibrate_example.py
│   └── process_video.py
├── main.py                # CLI application
├── config.yaml            # Configuration file
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Technical Details

### Speed Calculation

Speed is calculated using the physics formula:

```
v = d / t

where:
- v: speed (m/s, converted to km/h)
- d: distance traveled (meters)
- t: time elapsed (seconds)
```

**Process:**

1. Track vehicle center point across frames
2. Calculate pixel displacement between frames
3. Convert pixels to meters using calibration
4. Calculate time delta using video FPS
5. Compute speed and apply moving average smoothing

### Tracking Algorithm

ByteTrack uses a two-stage association:

1. High-confidence detections matched to existing tracks
2. Low-confidence detections matched to unmatched tracks

This improves robustness to occlusions and missed detections.

## Limitations

- **Static camera required**: System assumes fixed camera position
- **Flat road assumption**: Best accuracy on flat surfaces
- **Perspective distortion**: Accuracy decreases with distance from calibration area
- **Occlusions**: Tracking may fail with heavy occlusions
- **Weather conditions**: Performance degrades in poor visibility

## Citation

If you use this system in academic research, please cite:

```
@software{vehicle_speed_estimation,
  title={Vision-Based Vehicle Speed Estimation System},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/vehicle-speed}
}
```

## License

This project is provided for educational and research purposes.

## Acknowledgments

- **YOLOv8**: Ultralytics YOLO for object detection
- **ByteTrack**: Multi-object tracking algorithm
- **OpenCV**: Computer vision library

## Support

For issues, questions, or contributions, please open an issue on the project repository.

---

**Built with ❤️ for computer vision research and traffic analysis**
