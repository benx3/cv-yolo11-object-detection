"""
Violation Detector
Detects vehicles that stop/park in restricted zones (No Parking zones).
"""
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from pathlib import Path
from datetime import datetime
import time
import cv2
import numpy as np
import threading
from queue import Queue, Empty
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
        self.config = config  # Store config for later use
        self._create_zones(config)
        
        # Get display classes from config (for visualization)
        # Collect all target_classes from all zones
        self.display_classes = self._get_all_target_classes(config)
        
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
        
        # Violation capture settings
        self.capture_enabled = True
        self.capture_base_dir = Path("xevipham")
        self.current_frame: Optional[np.ndarray] = None  # Store current frame for capture
        
        # Background capture thread (non-blocking)
        self._capture_queue: Queue = Queue(maxsize=50)  # Max 50 pending captures
        self._capture_thread: Optional[threading.Thread] = None
        self._capture_running = False
        self._start_capture_thread()
        
        logger.info(f"ViolationDetector initialized with {len(self.zones)} zones")
        logger.info(f"Violation capture enabled (background thread), saving to: {self.capture_base_dir}")
    
    def _start_capture_thread(self):
        """Start background thread for image capture."""
        self._capture_running = True
        self._capture_thread = threading.Thread(target=self._capture_worker, daemon=True)
        self._capture_thread.start()
        logger.info("Violation capture background thread started")
    
    def _capture_worker(self):
        """Background worker that processes capture queue."""
        while self._capture_running:
            try:
                # Wait for capture task (timeout to check _capture_running)
                task = self._capture_queue.get(timeout=1.0)
                
                if task is None:  # Poison pill to stop
                    break
                
                # Unpack task
                frame, track_id, class_name, zone_name = task
                
                # Do the actual capture (I/O intensive)
                self._do_capture(frame, track_id, class_name, zone_name)
                
            except Empty:
                continue  # Timeout, check _capture_running and loop
            except Exception as e:
                logger.error(f"Capture worker error: {e}")
        
        logger.info("Violation capture background thread stopped")
    
    def _do_capture(self, frame: np.ndarray, track_id: int, class_name: str, zone_name: str) -> Optional[str]:
        """
        Actually save the image to disk (runs in background thread).
        """
        try:
            # Create folder: xevipham/day-month-year
            now = datetime.now()
            date_folder = now.strftime("%d-%m-%Y")
            save_dir = self.capture_base_dir / date_folder
            save_dir.mkdir(parents=True, exist_ok=True)
            
            # Create filename: classname_trackingID_timestamp.jpg
            timestamp = now.strftime("%H%M%S")
            filename = f"{class_name}_{track_id}_{timestamp}.jpg"
            filepath = save_dir / filename
            
            # Save image (this is the slow I/O operation)
            cv2.imwrite(str(filepath), frame)
            
            logger.info(
                f"📸 Violation captured: {filepath} | "
                f"Zone: {zone_name}, Class: {class_name}, Track: {track_id}"
            )
            
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Failed to capture violation: {e}")
            return None
    
    def stop(self):
        """Stop the capture thread."""
        self._capture_running = False
        self._capture_queue.put(None)  # Poison pill
        if self._capture_thread:
            self._capture_thread.join(timeout=2.0)
        logger.info("ViolationDetector stopped")
    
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
    
    def _get_all_target_classes(self, config: dict) -> List[str]:
        """
        Get all target classes from violation zones config.
        
        Returns:
            List of unique vehicle classes to detect violations for
        """
        all_classes = set()
        for zone_config in config.get('violation_zones', []):
            if zone_config.get('enabled', True):
                target_classes = zone_config.get('target_classes', [])
                if target_classes:
                    all_classes.update(target_classes)
        
        # If no target_classes specified, use default vehicle classes from config
        if not all_classes:
            vehicle_classes = config.get('vehicle_classes', {})
            all_classes = set(vehicle_classes.values())
        
        # Sort for consistent display order
        class_order = ['car', 'motorcycle', 'bus', 'truck', 'bicycle']
        sorted_classes = [c for c in class_order if c in all_classes]
        # Add any remaining classes not in order
        sorted_classes.extend([c for c in all_classes if c not in sorted_classes])
        
        logger.info(f"Violation detection target classes: {sorted_classes}")
        return sorted_classes
    
    def set_current_frame(self, frame: np.ndarray):
        """Set current frame reference for violation capture (no copy - fast)."""
        self.current_frame = frame  # Just store reference, copy only when capturing
    
    def capture_violation(self, track_id: int, class_name: str, zone_name: str) -> bool:
        """
        Queue violation image capture (non-blocking).
        
        Args:
            track_id: Vehicle track ID
            class_name: Vehicle class name
            zone_name: Violation zone name
            
        Returns:
            True if queued successfully, False otherwise
        """
        if not self.capture_enabled or self.current_frame is None:
            logger.warning("Cannot capture: capture disabled or no frame available")
            return False
        
        try:
            # Copy frame now (before it changes) and queue for background save
            frame_copy = self.current_frame.copy()
            
            # Try to add to queue (non-blocking)
            try:
                self._capture_queue.put_nowait((frame_copy, track_id, class_name, zone_name))
                logger.debug(f"Queued violation capture: {class_name}_{track_id}")
                return True
            except:
                # Queue full - skip this capture (don't block main thread)
                logger.warning(f"Capture queue full, skipping capture for track {track_id}")
                return False
            
        except Exception as e:
            logger.error(f"Failed to queue violation capture: {e}")
            return False
    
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
                                
                                # Capture violation image
                                self.capture_violation(track_id, class_name, zone.name)
                                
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
        
        # Total violations by class (from config, not hardcoded)
        total_violations = sum(self.violation_counts.values())
        class_order = self.display_classes  # Read from config instead of hardcode
        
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
