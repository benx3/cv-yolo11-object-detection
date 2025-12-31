"""Detection module for YOLO11 vehicle detection and tracking."""
from .yolo_detector import VehicleDetector
from .tracker import Track, TrackManager

__all__ = ['VehicleDetector', 'Track', 'TrackManager']
