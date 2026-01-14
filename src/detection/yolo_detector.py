"""
YOLO11 Vehicle Detector
Wraps Ultralytics YOLO11 model for vehicle detection and tracking.
"""
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import yaml
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results
from loguru import logger


class VehicleDetector:
    """YOLO11-based vehicle detector with tracking support."""
    
    def __init__(self, config_path: str = "configs/model.yaml"):
        """
        Initialize YOLO11 detector.
        
        Args:
            config_path: Path to model configuration file
        """
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
        # Model settings
        self.weights_path = self.config['model']['weights']
        self.device = self.config['model']['device']
        self.half = self.config['model']['half']
        self.conf_threshold = self.config['model']['conf_threshold']
        self.iou_threshold = self.config['model']['iou_threshold']
        
        # Target classes and names
        self.target_classes = self.config['classes']
        self.class_names = self.config['class_names']
        
        # Inference settings
        self.imgsz = self.config['inference']['imgsz']
        self.max_det = self.config['inference']['max_det']
        self.augment = self.config['inference'].get('augment', False)
        
        # Load model
        self.model = self._load_model()
        
        logger.info(
            f"VehicleDetector initialized - "
            f"Model: {self.weights_path}, Device: {self.device}, "
            f"Classes: {list(self.class_names.values())}"
        )
    
    def _load_config(self) -> dict:
        """Load model configuration from YAML."""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def _load_model(self) -> YOLO:
        """Load YOLO11 model."""
        logger.info(f"Loading YOLO11 model: {self.weights_path}")
        
        try:
            model = YOLO(self.weights_path)
            
            # Move to device
            model.to(self.device)
            
            # Enable half precision if specified
            if self.half:
                logger.info("Enabling half-precision (FP16) inference")
            
            logger.success("Model loaded successfully")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def detect(
        self,
        frame: np.ndarray,
        conf: Optional[float] = None,
        iou: Optional[float] = None
    ) -> Results:
        """
        Detect vehicles in a frame (without tracking).
        
        Args:
            frame: Input frame (BGR format)
            conf: Confidence threshold (overrides config)
            iou: IoU threshold (overrides config)
            
        Returns:
            Ultralytics Results object
        """
        conf = conf or self.conf_threshold
        iou = iou or self.iou_threshold
        
        results = self.model.predict(
            frame,
            conf=conf,
            iou=iou,
            classes=self.target_classes,
            imgsz=self.imgsz,
            max_det=self.max_det,
            half=self.half,
            augment=self.augment,  # Test-time augmentation
            verbose=False
        )
        
        return results[0] if results else None
    
    def track(
        self,
        frame: np.ndarray,
        persist: bool = True,
        tracker: str = "bytetrack.yaml",
        conf: Optional[float] = None,
        iou: Optional[float] = None
    ) -> Results:
        """
        Detect and track vehicles in a frame.
        
        Args:
            frame: Input frame (BGR format)
            persist: Maintain track IDs across frames
            tracker: Tracker config file name
            conf: Confidence threshold (overrides config)
            iou: IoU threshold (overrides config)
            
        Returns:
            Ultralytics Results object with tracking IDs
        """
        conf = conf or self.conf_threshold
        iou = iou or self.iou_threshold
        
        results = self.model.track(
            frame,
            persist=persist,
            tracker=tracker,
            conf=conf,
            iou=iou,
            classes=self.target_classes,
            imgsz=self.imgsz,
            max_det=self.max_det,
            half=self.half,
            augment=self.augment,  # Test-time augmentation
            verbose=False
        )
        
        return results[0] if results else None
    
    def parse_detections(self, results: Results) -> List[Dict]:
        """
        Parse YOLO results into a list of detection dictionaries.
        
        Args:
            results: Ultralytics Results object
            
        Returns:
            List of detection dicts with keys: track_id, class_id, class_name, 
            bbox, confidence, center
        """
        if results is None or results.boxes is None:
            return []
        
        detections = []
        boxes = results.boxes
        
        for box in boxes:
            # Extract box data
            xyxy = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            
            # Track ID (only available with tracking)
            track_id = int(box.id[0]) if box.id is not None else None
            
            # Calculate center
            center_x = int((xyxy[0] + xyxy[2]) / 2)
            center_y = int((xyxy[1] + xyxy[3]) / 2)
            
            detection = {
                'track_id': track_id,
                'class_id': cls_id,
                'class_name': self.class_names.get(cls_id, f'class_{cls_id}'),
                'bbox': xyxy.tolist(),  # [x1, y1, x2, y2]
                'confidence': conf,
                'center': (center_x, center_y)
            }
            
            detections.append(detection)
        
        return detections
    
    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Dict],
        show_track_id: bool = True,
        show_confidence: bool = False,
        thickness: int = 2
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels on frame.
        
        Args:
            frame: Input frame
            detections: List of detection dicts from parse_detections()
            show_track_id: Show track IDs in labels
            show_confidence: Show confidence scores
            thickness: Box line thickness
            
        Returns:
            Annotated frame
        """
        # Ensure frame is writable (ffmpeg frames may be readonly)
        if not frame.flags.writeable:
            frame = frame.copy()
        annotated = frame
        
        # Color map for classes (BGR)
        color_map = {
            1: (255, 255, 0),   # bicycle - Cyan
            2: (0, 255, 0),     # car - Green
            3: (0, 165, 255),   # motorcycle - Orange
            5: (0, 0, 255),     # bus - Red
            7: (255, 0, 255)    # truck - Magenta
        }
        
        for det in detections:
            # Get bbox coordinates
            x1, y1, x2, y2 = map(int, det['bbox'])
            
            # Get color
            color = color_map.get(det['class_id'], (255, 255, 255))
            
            # Draw bounding box (ultra thin for speed)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1)
            
            # Only draw label for cars with track ID (skip others for speed)
            if show_track_id and det['track_id'] is not None:
                label = f"{det['class_name']} | ID:{det['track_id']}"
                
                # Simple background - fixed size
                label_bg_height = 18
                cv2.rectangle(
                    annotated,
                    (x1, y1 - label_bg_height),
                    (x1 + len(label) * 8, y1),
                    color,
                    -1
                )
                
                # Draw label text (optimized)
                cv2.putText(
                    annotated,
                    label,
                    (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,  # Smaller font
                    (0, 0, 0),
                    1
                )
        
        return annotated
    
    def get_model_info(self) -> Dict:
        """Get model information and statistics."""
        return {
            'model_type': 'YOLO11',
            'weights': str(self.weights_path),
            'device': str(self.device),
            'half_precision': self.half,
            'input_size': self.imgsz,
            'target_classes': list(self.class_names.values()),
            'conf_threshold': self.conf_threshold,
            'iou_threshold': self.iou_threshold
        }


def test_detector():
    """Test the vehicle detector with a sample image."""
    import urllib.request
    
    # Create detector
    detector = VehicleDetector()
    
    # Download sample image
    logger.info("Downloading sample image...")
    sample_url = "https://ultralytics.com/images/bus.jpg"
    urllib.request.urlretrieve(sample_url, "test_image.jpg")
    
    # Load image
    frame = cv2.imread("test_image.jpg")
    logger.info(f"Image loaded: {frame.shape}")
    
    # Test detection (without tracking)
    logger.info("Testing detection...")
    results = detector.detect(frame)
    detections = detector.parse_detections(results)
    logger.info(f"Detected {len(detections)} vehicles")
    
    for det in detections:
        logger.info(f"  - {det['class_name']}: {det['confidence']:.2f}")
    
    # Draw and save
    annotated = detector.draw_detections(frame, detections)
    cv2.imwrite("test_detection.jpg", annotated)
    logger.success("Result saved to test_detection.jpg")
    
    # Print model info
    info = detector.get_model_info()
    logger.info(f"Model info: {info}")


if __name__ == "__main__":
    test_detector()
