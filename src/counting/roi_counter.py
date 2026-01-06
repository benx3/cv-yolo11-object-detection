"""
ROI (Region of Interest) Counter
Counts vehicles entering/exiting defined polygon regions.
"""
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import time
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
        # CRITICAL: Ensure frame is writable (ffmpeg frames are readonly)
        if not frame.flags.writeable:
            frame = frame.copy()
        
        # Create overlay for transparency
        overlay = frame.copy()
        
        # Draw filled polygon
        cv2.fillPoly(overlay, [self.vertices], self.color)
        
        # Blend with original frame - write to new array to avoid readonly issues
        blended = cv2.addWeighted(overlay, self.alpha, frame, 1 - self.alpha, 0)
        
        # Draw border on blended frame
        cv2.polylines(blended, [self.vertices], True, self.color, 2)
        
        # Draw region name
        centroid = self.vertices.mean(axis=0).astype(int)
        cv2.putText(
            blended,
            self.name,
            tuple(centroid),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            self.color,
            2
        )
        
        return blended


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
        
        # Vehicle classes to track (same as line counter)
        self.vehicle_classes = config.get('vehicle_classes', {
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            5: "bus",
            7: "truck"
        })
        
        # Track states: {track_id: {region_name: inside_status}}
        self.track_states: Dict[int, Dict[str, bool]] = {}
        
        # Track info: {track_id: {'class_name': str, 'last_seen': timestamp, 'last_position': (x,y)}}
        self.track_info: Dict[int, Dict] = {}
        
        # Track timeout (seconds) - keep track state even after not seeing the vehicle
        self.track_timeout = 5.0
        
        # Counts: {region_name: {'enter': {class: count}, 'exit': {class: count}}}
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
            self.counts[region.name] = {
                'enter': defaultdict(int),  # {class_name: count}
                'exit': defaultdict(int)    # {class_name: count}
            }
    
    def update(self, detections: List[Dict]):
        """
        Update ROI counter with new detections.
        
        Args:
            detections: List of detection dicts with track_id and center
        """
        current_time = time.time()
        active_tracks = set()
        
        # Process current detections
        for det in detections:
            track_id = det['track_id']
            if track_id is None:
                continue
            
            active_tracks.add(track_id)
            center = det['center']
            class_name = det['class_name']
            
            # Initialize track state if new
            if track_id not in self.track_states:
                self.track_states[track_id] = {
                    region.name: False for region in self.regions
                }
            
            # Update track info
            self.track_info[track_id] = {
                'class_name': class_name,
                'last_seen': current_time,
                'last_position': center
            }
            
            # Check each region
            for region in self.regions:
                was_inside = self.track_states[track_id][region.name]
                is_inside = region.contains_point(center)
                
                # Detect enter/exit events
                if not was_inside and is_inside:
                    # Entered region
                    self.counts[region.name]['enter'][class_name] += 1
                    total_in = sum(self.counts[region.name]['enter'].values())
                    logger.warning(
                        f"🚗 Track {track_id} ({class_name}) "
                        f"ENTERED region '{region.name}' | Total IN: {total_in} ({class_name}: {self.counts[region.name]['enter'][class_name]})"
                    )
                
                elif was_inside and not is_inside:
                    # Exited region
                    self.counts[region.name]['exit'][class_name] += 1
                    total_out = sum(self.counts[region.name]['exit'].values())
                    logger.warning(
                        f"🚗 Track {track_id} ({class_name}) "
                        f"EXITED region '{region.name}' | Total OUT: {total_out} ({class_name}: {self.counts[region.name]['exit'][class_name]})"
                    )
                
                # Update state
                self.track_states[track_id][region.name] = is_inside
        
        # Handle tracks that disappeared (possible exits)
        # Check tracks that haven't been seen recently
        tracks_to_remove = []
        for track_id, info in self.track_info.items():
            if track_id not in active_tracks:
                # Track not in current frame
                time_since_seen = current_time - info['last_seen']
                
                if time_since_seen > self.track_timeout:
                    # Track has timed out - check if it was inside and count as exit
                    if track_id in self.track_states:
                        for region in self.regions:
                            if self.track_states[track_id][region.name]:
                                # Was inside, now gone - count as exit
                                class_name = info['class_name']
                                self.counts[region.name]['exit'][class_name] += 1
                                total_out = sum(self.counts[region.name]['exit'].values())
                                logger.warning(
                                    f"🚗 Track {track_id} ({class_name}) "
                                    f"TIMEOUT EXIT from '{region.name}' | Total OUT: {total_out} ({class_name}: {self.counts[region.name]['exit'][class_name]})"
                                )
                    
                    tracks_to_remove.append(track_id)
        
        # Clean up old tracks
        for track_id in tracks_to_remove:
            if track_id in self.track_states:
                del self.track_states[track_id]
            if track_id in self.track_info:
                del self.track_info[track_id]
    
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
        line_height = 25
        
        # Define class order (same as line counter)
        class_order = ["bicycle", "car", "motorcycle", "bus", "truck"]
        
        for region_idx, (region_name, counts) in enumerate(self.counts.items()):
            current_y = y + region_idx * 120  # More space for multi-line display
            
            # Region title with background
            title = f"ROI: {region_name}"
            (title_width, title_height), _ = cv2.getTextSize(
                title, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(
                frame,
                (x - 5, current_y - title_height - 5),
                (x + title_width + 5, current_y + 5),
                (0, 100, 0),  # Dark green background
                -1
            )
            cv2.putText(
                frame, title, (x, current_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )
            current_y += line_height
            
            # IN counts - show all classes
            enter_counts = counts['enter']
            total_in = sum(enter_counts.values())
            in_parts = [f"{cls}={enter_counts.get(cls, 0)}" for cls in class_order]
            in_text = f"  IN({total_in}): " + ", ".join(in_parts)
            (in_width, in_height), _ = cv2.getTextSize(
                in_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                frame,
                (x - 5, current_y - in_height - 5),
                (x + in_width + 5, current_y + 5),
                (0, 0, 0),  # Black background
                -1
            )
            cv2.putText(
                frame, in_text, (x, current_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2  # Green
            )
            current_y += line_height
            
            # OUT counts - show all classes
            exit_counts = counts['exit']
            total_out = sum(exit_counts.values())
            out_parts = [f"{cls}={exit_counts.get(cls, 0)}" for cls in class_order]
            out_text = f"  OUT({total_out}): " + ", ".join(out_parts)
            (out_width, out_height), _ = cv2.getTextSize(
                out_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                frame,
                (x - 5, current_y - out_height - 5),
                (x + out_width + 5, current_y + 5),
                (0, 0, 0),  # Black background
                -1
            )
            cv2.putText(
                frame, out_text, (x, current_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2  # Red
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
