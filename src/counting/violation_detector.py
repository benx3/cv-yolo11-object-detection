"""
Violation Detector
Detects vehicles that stop/park in restricted zones (No Parking zones).
"""
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import time
import cv2
import numpy as np
from loguru import logger


class ViolationZone:
    """Represents a no-parking/restricted zone for violation detection."""
    
    def __init__(
        self,
        name: str,
        vertices: List[Tuple[int, int]],
        color: Tuple[int, int, int] = (0, 0, 255),  # Red for violation
        alpha: float = 0.2,
        stop_threshold_seconds: float = 3.0,  # Time stopped before violation
        movement_threshold: int = 15,  # Pixels moved to consider "moving"
        target_classes: List[str] = None  # Only detect violations for these classes
    ):
        """
        Initialize violation zone.
        
        Args:
            name: Zone name
            vertices: Polygon vertices
            color: Zone color (BGR)
            alpha: Transparency
            stop_threshold_seconds: Seconds stopped before violation
            movement_threshold: Min pixels moved to not be "stopped"
            target_classes: List of vehicle classes to detect (e.g., ['car', 'bus', 'truck'])
                           If None, detect all classes
        """
        self.name = name
        self.vertices = np.array(vertices, dtype=np.int32)
        self.color = color
        self.alpha = alpha
        self.stop_threshold = stop_threshold_seconds
        self.movement_threshold = movement_threshold
        self.target_classes = target_classes or []  # Empty list = all classes
        
        logger.info(
            f"Violation zone '{name}' created: "
            f"stop_threshold={stop_threshold_seconds}s, "
            f"movement_threshold={movement_threshold}px, "
            f"target_classes={target_classes or 'all'}"
        )
    
    def contains_point(self, point: Tuple[int, int]) -> bool:
        """Check if point is inside violation zone."""
        result = cv2.pointPolygonTest(self.vertices, point, False)
        return result >= 0
    
    def should_detect_class(self, class_name: str) -> bool:
        """Check if this vehicle class should be detected for violations."""
        if not self.target_classes:  # Empty list = detect all
            return True
        return class_name in self.target_classes
    
    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Draw violation zone on frame."""
        # Ensure frame is writable
        if not frame.flags.writeable:
            frame = frame.copy()
        
        # Create overlay for transparency
        overlay = frame.copy()
        
        # Draw filled polygon
        cv2.fillPoly(overlay, [self.vertices], self.color)
        
        # Blend
        blended = cv2.addWeighted(overlay, self.alpha, frame, 1 - self.alpha, 0)
        
        # Draw border (thicker red line for warning)
        cv2.polylines(blended, [self.vertices], True, self.color, 3)
        
        # Draw zone name with "NO PARKING" warning
        centroid = self.vertices.mean(axis=0).astype(int)
        text = f"NO PARKING: {self.name}"
        
        # Draw text background
        (text_width, text_height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
        )
        cv2.rectangle(
            blended,
            (centroid[0] - text_width // 2 - 5, centroid[1] - text_height - 5),
            (centroid[0] + text_width // 2 + 5, centroid[1] + 5),
            (0, 0, 0),
            -1
        )
        
        # Draw text
        cv2.putText(
            blended,
            text,
            (centroid[0] - text_width // 2, centroid[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            self.color,
            2
        )
        
        return blended


class ViolationDetector:
    """Detects parking violations in restricted zones."""
    
    def __init__(self, config: dict):
        """
        Initialize violation detector.
        
        Args:
            config: Configuration dict with violation zones
        """
        self.zones: List[ViolationZone] = []
        self._create_zones(config)
        
        # Track info: {track_id: {
        #   'class_name': str, 
        #   'first_seen_in_zone': timestamp,
        #   'last_position': (x, y),
        #   'is_stopped': bool,
        #   'violation_counted': bool
        # }}
        self.track_info: Dict[int, Dict] = {}
        
        # Global set of track IDs that have been counted (NEVER count again)
        self.violated_track_ids: set = set()
        
        # Violations by zone: {zone_name: {track_id: {'class': str, 'time': timestamp}}}
        self.violations: Dict[str, Dict[int, Dict]] = defaultdict(dict)
        
        # Total violation count by class
        self.violation_counts: Dict[str, int] = defaultdict(int)
        
        logger.info(f"ViolationDetector initialized with {len(self.zones)} zones")
    
    def _create_zones(self, config: dict):
        """Create violation zones from configuration."""
        for zone_config in config.get('violation_zones', []):
            if not zone_config.get('enabled', True):
                continue
            
            zone = ViolationZone(
                name=zone_config['name'],
                vertices=zone_config['vertices'],
                color=tuple(zone_config.get('color', [0, 0, 255])),
                alpha=zone_config.get('alpha', 0.2),
                stop_threshold_seconds=zone_config.get('stop_threshold', 3.0),
                movement_threshold=zone_config.get('movement_threshold', 15),
                target_classes=zone_config.get('target_classes', [])  # NEW: filter classes
            )
            self.zones.append(zone)
    
    def update(self, detections: List[Dict]):
        """
        Update violation detector with new detections.
        
        Args:
            detections: List of detection dicts with track_id, center, class_name
        """
        current_time = time.time()
        active_tracks = set()
        
        for det in detections:
            track_id = det['track_id']
            if track_id is None:
                continue
            
            active_tracks.add(track_id)
            center = det['center']
            class_name = det['class_name']
            
            # Check each violation zone
            for zone in self.zones:
                is_in_zone = zone.contains_point(center)
                
                # Skip if this vehicle class is not targeted for this zone
                if not zone.should_detect_class(class_name):
                    continue
                
                # CRITICAL: Skip if this track_id already violated (globally)
                if track_id in self.violated_track_ids:
                    continue  # Never count this vehicle again
                
                if is_in_zone:
                    # Vehicle is in violation zone
                    if track_id not in self.track_info:
                        # First time seeing this vehicle in zone
                        self.track_info[track_id] = {
                            'class_name': class_name,
                            'first_seen_in_zone': current_time,
                            'last_position': center,
                            'is_stopped': False,
                            'violation_counted': False
                        }
                        logger.debug(f"Track {track_id} ({class_name}) entered violation zone '{zone.name}'")
                    else:
                        # Vehicle already tracked - check if stopped
                        info = self.track_info[track_id]
                        
                        # CRITICAL: If already counted as violation, skip further processing
                        if info['violation_counted']:
                            # Update position but don't count again
                            info['last_position'] = center
                            continue  # Skip to next zone
                        
                        last_pos = info['last_position']
                        
                        # Calculate movement
                        distance = np.sqrt(
                            (center[0] - last_pos[0])**2 + 
                            (center[1] - last_pos[1])**2
                        )
                        
                        if distance < zone.movement_threshold:
                            # Vehicle is stationary
                            info['is_stopped'] = True
                            time_in_zone = current_time - info['first_seen_in_zone']
                            
                            # Check if stopped long enough to be violation (only if not counted yet)
                            if time_in_zone >= zone.stop_threshold:
                                # VIOLATION DETECTED!
                                self.violations[zone.name][track_id] = {
                                    'class': class_name,
                                    'time': current_time,
                                    'duration': time_in_zone
                                }
                                self.violation_counts[class_name] += 1
                                info['violation_counted'] = True
                                
                                # Add to global violated set - NEVER count this track_id again
                                self.violated_track_ids.add(track_id)
                                
                                logger.warning(
                                    f"🚨 VIOLATION! Track {track_id} ({class_name}) "
                                    f"stopped {time_in_zone:.1f}s in '{zone.name}' | "
                                    f"Total violations: {sum(self.violation_counts.values())}"
                                )
                        else:
                            # Vehicle moved - reset timer (only if not yet violated)
                            info['is_stopped'] = False
                            info['first_seen_in_zone'] = current_time
                        
                        # Update last position
                        info['last_position'] = center
                else:
                    # Vehicle left zone - clean up if not violated
                    if track_id in self.track_info and not self.track_info[track_id]['violation_counted']:
                        del self.track_info[track_id]
        
        # Clean up old tracks (not seen for 10 seconds)
        tracks_to_remove = []
        for track_id, info in self.track_info.items():
            if track_id not in active_tracks:
                if current_time - info['first_seen_in_zone'] > 10:
                    tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.track_info[track_id]
    
    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        """Draw all violation zones on frame."""
        for zone in self.zones:
            frame = zone.draw(frame)
        return frame
    
    def draw_violations(
        self, 
        frame: np.ndarray, 
        position: Tuple[int, int] = (10, 500)
    ) -> np.ndarray:
        """Draw violation statistics on frame."""
        x, y = position
        line_height = 35
        
        # Title
        title = "PARKING VIOLATIONS"
        (title_width, title_height), _ = cv2.getTextSize(
            title, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
        )
        cv2.rectangle(
            frame,
            (x - 5, y - title_height - 5),
            (x + title_width + 5, y + 5),
            (0, 0, 128),  # Dark red background
            -1
        )
        cv2.putText(
            frame, title, (x, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
        )
        y += line_height
        
        # Total violations by class
        total_violations = sum(self.violation_counts.values())
        class_order = [ "car", "bus", "truck"]
        
        violation_parts = [
            f"{cls}={self.violation_counts.get(cls, 0)}" 
            for cls in class_order
        ]
        violations_text = f"Total: {total_violations} | " + ", ".join(violation_parts)
        
        (viol_width, viol_height), _ = cv2.getTextSize(
            violations_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        cv2.rectangle(
            frame,
            (x - 5, y - viol_height - 5),
            (x + viol_width + 5, y + 5),
            (0, 0, 0),
            -1
        )
        cv2.putText(
            frame, violations_text, (x, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )
        y += line_height
        
        # Current violators in each zone
        for zone_name, violators in self.violations.items():
            if violators:
                zone_text = f"{zone_name}: {len(violators)} vehicles"
                cv2.putText(
                    frame, zone_text, (x + 10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
                )
                y += 25
        
        return frame
    
    def get_violation_counts(self) -> Dict[str, int]:
        """Get total violation counts by class."""
        return dict(self.violation_counts)
    
    def reset_violations(self):
        """Reset all violation counts."""
        self.violations.clear()
        self.violation_counts.clear()
        self.track_info.clear()
        self.violated_track_ids.clear()  # Clear global violation set
        logger.info("Violation counts reset")
