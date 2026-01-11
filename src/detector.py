"""
Vehicle detection module using YOLOv8.
"""

import torch
import numpy as np
from ultralytics import YOLO
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class VehicleDetector:
    """
    Vehicle detector using pretrained YOLO model.
    
    Detects vehicles (car, motorcycle, bus, truck) in video frames
    and returns bounding boxes with confidence scores.
    """
    
    # COCO class names for vehicle types
    VEHICLE_CLASS_NAMES = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck"
    }
    
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "cuda",
        vehicle_classes: Optional[List[str]] = None
    ):
        """
        Initialize vehicle detector.
        
        Args:
            model_path: Path to YOLO model weights
            confidence_threshold: Minimum confidence for detections
            iou_threshold: IOU threshold for NMS
            device: Device to run inference on (cuda/cpu/mps)
            vehicle_classes: List of vehicle class names to detect
        """
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = self._get_device(device)
        
        # Set vehicle classes to detect
        if vehicle_classes is None:
            vehicle_classes = ["car", "motorcycle", "bus", "truck"]
        self.vehicle_classes = vehicle_classes
        
        # Get COCO class IDs for vehicle classes
        self.vehicle_class_ids = [
            class_id for class_id, name in self.VEHICLE_CLASS_NAMES.items()
            if name in self.vehicle_classes
        ]
        
        logger.info(f"Initializing YOLO model: {model_path}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Detecting vehicle classes: {self.vehicle_classes}")
        
        # Load YOLO model
        try:
            self.model = YOLO(model_path)
            self.model.to(self.device)
            logger.info("YOLO model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise
    
    def _get_device(self, device: str) -> str:
        """
        Get available device for inference.
        
        Args:
            device: Requested device
            
        Returns:
            Available device string
        """
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            return "cpu"
        elif device == "mps" and not torch.backends.mps.is_available():
            logger.warning("MPS not available, falling back to CPU")
            return "cpu"
        return device
    
    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Detect vehicles in a frame.
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            Tuple of (bboxes, confidences, class_ids)
            - bboxes: Array of shape (N, 4) with format [x1, y1, x2, y2]
            - confidences: Array of shape (N,) with confidence scores
            - class_ids: Array of shape (N,) with COCO class IDs
        """
        # Run inference
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False
        )[0]
        
        # Extract detections
        bboxes = []
        confidences = []
        class_ids = []
        
        if results.boxes is not None and len(results.boxes) > 0:
            for box in results.boxes:
                # Get class ID
                class_id = int(box.cls[0])
                
                # Filter for vehicle classes only
                if class_id in self.vehicle_class_ids:
                    # Get bounding box coordinates (x1, y1, x2, y2)
                    bbox = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0])
                    
                    bboxes.append(bbox)
                    confidences.append(confidence)
                    class_ids.append(class_id)
        
        # Convert to numpy arrays
        bboxes = np.array(bboxes) if bboxes else np.empty((0, 4))
        confidences = np.array(confidences) if confidences else np.empty((0,))
        class_ids = np.array(class_ids, dtype=int) if class_ids else np.empty((0,), dtype=int)
        
        return bboxes, confidences, class_ids
    
    def get_class_name(self, class_id: int) -> str:
        """
        Get class name from COCO class ID.
        
        Args:
            class_id: COCO class ID
            
        Returns:
            Class name string
        """
        return self.VEHICLE_CLASS_NAMES.get(class_id, "unknown")
    
    def __repr__(self) -> str:
        return (
            f"VehicleDetector(model={self.model.model_name}, "
            f"device={self.device}, "
            f"conf_thresh={self.confidence_threshold})"
        )
