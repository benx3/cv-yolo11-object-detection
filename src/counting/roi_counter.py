"""
ROI (Region of Interest) Counter
Counts vehicles entering/exiting defined polygon regions.
"""
from typing import List, Dict, Tuple, Optional
import cv2
import numpy as np
from loguru import logger


class ROIRegion:
    """Represents a polygon region of interest for counting."""
    
    def __init__(
        self,
        name: str,
        vertices: List[Tuple[int, int]],
        color: Tuple[int, int, int] = (255, 0, 0),
        alpha: float = 0.3
    ):
        """
        Initialize ROI region.
        
        Args:
            name: Region name/identifier
            vertices: List of polygon vertices [(x1, y1), (x2, y2), ...]
            color: Region color (BGR)
            alpha: Transparency (0.0-1.0)
        """
        self.name = name
        self.vertices = np.array(vertices, dtype=np.int32)
        self.color = color
        self.alpha = alpha
        
        logger.info(f"ROI region '{name}' created with {len(vertices)} vertices")
    
    def contains_point(self, point: Tuple[int, int]) -> bool:
        """
        Check if a point is inside the ROI polygon.
        
        Args:
            point: Point coordinates (x, y)
            
        Returns:
            True if point is inside polygon
        """
        result = cv2.pointPolygonTest(self.vertices, point, False)
        return result >= 0
    
    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Draw the ROI region on frame with transparency."""
        # Create overlay for transparency
        overlay = frame.copy()
        
        # Draw filled polygon
        cv2.fillPoly(overlay, [self.vertices], self.color)
        
        # Blend with original frame
        cv2.addWeighted(overlay, self.alpha, frame, 1 - self.alpha, 0, frame)
        
        # Draw border
        cv2.polylines(frame, [self.vertices], True, self.color, 2)
        
        # Draw region name
        centroid = self.vertices.mean(axis=0).astype(int)
        cv2.putText(
            frame,
            self.name,
            tuple(centroid),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            self.color,
            2
        )
        
        return frame


class ROICounter:
    """Counts vehicles entering and exiting ROI regions."""
    
    def __init__(self, config: dict):
        """
        Initialize ROI counter.
        
        Args:
            config: Configuration dict with ROI region definitions
        """
        self.regions: List[ROIRegion] = []
        self._create_regions(config)
        
        # Track states: {track_id: {region_name: inside_status}}
        self.track_states: Dict[int, Dict[str, bool]] = {}
        
        # Counts: {region_name: {'enter': count, 'exit': count}}
        self.counts: Dict[str, Dict[str, int]] = {}
        self._initialize_counts()
        
        logger.info(f"ROICounter initialized with {len(self.regions)} regions")
    
    def _create_regions(self, config: dict):
        """Create ROI regions from configuration."""
        for region_config in config.get('roi_regions', []):
            if not region_config.get('enabled', True):
                continue
            
            region = ROIRegion(
                name=region_config['name'],
                vertices=region_config['vertices'],
                color=tuple(region_config.get('color', [255, 0, 0])),
                alpha=region_config.get('alpha', 0.3)
            )
            self.regions.append(region)
    
    def _initialize_counts(self):
        """Initialize count dictionaries."""
        for region in self.regions:
            self.counts[region.name] = {'enter': 0, 'exit': 0}
    
    def update(self, detections: List[Dict]):
        """
        Update ROI counter with new detections.
        
        Args:
            detections: List of detection dicts with track_id and center
        """
        for det in detections:
            track_id = det['track_id']
            if track_id is None:
                continue
            
            center = det['center']
            
            # Initialize track state if new
            if track_id not in self.track_states:
                self.track_states[track_id] = {
                    region.name: False for region in self.regions
                }
            
            # Check each region
            for region in self.regions:
                was_inside = self.track_states[track_id][region.name]
                is_inside = region.contains_point(center)
                
                # Detect enter/exit events
                if not was_inside and is_inside:
                    # Entered region
                    self.counts[region.name]['enter'] += 1
                    logger.info(
                        f"Track {track_id} ({det['class_name']}) "
                        f"ENTERED region '{region.name}'"
                    )
                
                elif was_inside and not is_inside:
                    # Exited region
                    self.counts[region.name]['exit'] += 1
                    logger.info(
                        f"Track {track_id} ({det['class_name']}) "
                        f"EXITED region '{region.name}'"
                    )
                
                # Update state
                self.track_states[track_id][region.name] = is_inside
    
    def get_counts(self) -> Dict[str, Dict[str, int]]:
        """Get current counts for all regions."""
        return self.counts.copy()
    
    def draw_regions(self, frame: np.ndarray) -> np.ndarray:
        """Draw all ROI regions on frame."""
        for region in self.regions:
            frame = region.draw(frame)
        return frame
    
    def draw_counts(self, frame: np.ndarray, position: Tuple[int, int] = (10, 400)) -> np.ndarray:
        """Draw ROI count statistics on frame."""
        x, y = position
        
        for i, (region_name, counts) in enumerate(self.counts.items()):
            y_offset = y + i * 60
            
            text = f"{region_name}: In={counts['enter']}, Out={counts['exit']}"
            cv2.putText(
                frame,
                text,
                (x, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )
        
        return frame
    
    def reset_counts(self):
        """Reset all counts to zero."""
        self._initialize_counts()
        logger.info("ROI counts reset to zero")


def test_roi_counter():
    """Test the ROI counter."""
    # Create config
    config = {
        'roi_regions': [
            {
                'name': 'Zone A',
                'enabled': True,
                'vertices': [[200, 300], [600, 300], [600, 700], [200, 700]],
                'color': [255, 0, 0],
                'alpha': 0.3
            }
        ]
    }
    
    # Create counter
    counter = ROICounter(config)
    
    # Create test frame
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    
    # Simulate vehicle entering and exiting
    logger.info("Simulating vehicle movement...")
    
    # Outside -> Inside
    positions = [(100, 500), (300, 500), (400, 500)]
    for i, pos in enumerate(positions):
        detections = [
            {'track_id': 1, 'class_id': 2, 'class_name': 'car', 'center': pos}
        ]
        counter.update(detections)
        logger.info(f"Position {i+1}: {pos}")
    
    # Inside -> Outside
    positions = [(500, 500), (700, 500), (800, 500)]
    for i, pos in enumerate(positions):
        detections = [
            {'track_id': 1, 'class_id': 2, 'class_name': 'car', 'center': pos}
        ]
        counter.update(detections)
        logger.info(f"Position {i+4}: {pos}")
    
    # Get counts
    counts = counter.get_counts()
    logger.info(f"Final counts: {counts}")
    
    # Draw on frame
    frame = counter.draw_regions(frame)
    frame = counter.draw_counts(frame)
    
    cv2.imwrite("test_roi.jpg", frame)
    logger.success("Test ROI image saved to test_roi.jpg")


if __name__ == "__main__":
    test_roi_counter()
