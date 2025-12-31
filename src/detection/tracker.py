"""
Vehicle Tracker
Manages track state and history for counted vehicles.
"""
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict, deque
import time
import numpy as np
from loguru import logger


@dataclass
class Track:
    """Represents a single vehicle track."""
    track_id: int
    class_id: int
    class_name: str
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    positions: deque = field(default_factory=lambda: deque(maxlen=30))
    counted_directions: set = field(default_factory=set)
    active: bool = True
    confidence: float = 0.0  # Track confidence of class detection
    
    def update(self, center: Tuple[int, int], confidence: float = 0.0):
        """Update track with new position and confidence."""
        self.positions.append(center)
        self.last_seen = time.time()
        if confidence > 0:
            self.confidence = max(self.confidence, confidence)  # Keep highest confidence
    
    def get_last_position(self) -> Optional[Tuple[int, int]]:
        """Get most recent position."""
        return self.positions[-1] if self.positions else None
    
    def get_previous_position(self) -> Optional[Tuple[int, int]]:
        """Get second most recent position."""
        return self.positions[-2] if len(self.positions) >= 2 else None
    
    def get_trajectory(self) -> List[Tuple[int, int]]:
        """Get full trajectory."""
        return list(self.positions)
    
    def is_counted(self, direction: str) -> bool:
        """Check if track was counted in given direction."""
        return direction in self.counted_directions
    
    def mark_counted(self, direction: str):
        """Mark track as counted in given direction."""
        self.counted_directions.add(direction)
        logger.debug(f"Track {self.track_id} ({self.class_name}) counted in direction: {direction}")
    
    def age(self) -> float:
        """Get track age in seconds."""
        return time.time() - self.last_seen
    
    def duration(self) -> float:
        """Get total track duration in seconds."""
        return self.last_seen - self.first_seen


class TrackManager:
    """Manages all active and historical tracks."""
    
    def __init__(self, track_timeout: float = 30.0, min_track_length: int = 5):
        """
        Initialize track manager.
        
        Args:
            track_timeout: Time in seconds before removing inactive tracks
            min_track_length: Minimum number of positions before track is valid
        """
        self.track_timeout = track_timeout
        self.min_track_length = min_track_length
        
        self.active_tracks: Dict[int, Track] = {}
        self.completed_tracks: List[Track] = []
        
        self.total_tracks_created = 0
        self.total_tracks_completed = 0
        
        logger.info(
            f"TrackManager initialized - "
            f"timeout: {track_timeout}s, min_length: {min_track_length}"
        )
    
    def update(self, detections: List[Dict]):
        """
        Update tracks with new detections.
        
        Args:
            detections: List of detection dicts with track_id, class info, center
        """
        current_track_ids = set()
        
        # Update existing tracks and create new ones
        for det in detections:
            track_id = det['track_id']
            
            if track_id is None:
                continue  # Skip detections without track ID
            
            current_track_ids.add(track_id)
            
            if track_id in self.active_tracks:
                # Update existing track
                track = self.active_tracks[track_id]
                
                # Allow class update if new detection has higher confidence
                # This handles cases where distant vehicles are misclassified
                if track.class_name != det['class_name']:
                    new_conf = det.get('confidence', 0.0)
                    if new_conf > track.confidence:
                        logger.info(
                            f"📝 Class updated: Track {track_id} "
                            f"{track.class_name}(conf={track.confidence:.2f}) → "
                            f"{det['class_name']}(conf={new_conf:.2f})"
                        )
                        track.class_id = det['class_id']
                        track.class_name = det['class_name']
                        track.confidence = new_conf
                    else:
                        logger.debug(
                            f"Class change rejected: Track {track_id} kept as {track.class_name} "
                            f"(conf={track.confidence:.2f} > new={new_conf:.2f})"
                        )
                
                # Update position and confidence
                track.update(det['center'], det.get('confidence', 0.0))
            else:
                # Create new track
                track = Track(
                    track_id=track_id,
                    class_id=det['class_id'],
                    class_name=det['class_name'],
                    confidence=det.get('confidence', 0.0)
                )
                track.update(det['center'], det.get('confidence', 0.0))
                self.active_tracks[track_id] = track
                self.total_tracks_created += 1
                
                logger.debug(
                    f"New track created: ID={track_id}, class={det['class_name']}, conf={det.get('confidence', 0):.2f}"
                )
        
        # Remove timed-out tracks
        self._cleanup_old_tracks(current_track_ids)
    
    def _cleanup_old_tracks(self, current_track_ids: set):
        """Remove tracks that haven't been updated recently."""
        to_remove = []
        
        for track_id, track in self.active_tracks.items():
            # Check if track is still active in current frame
            if track_id not in current_track_ids:
                # Check if track has timed out
                if track.age() > self.track_timeout:
                    to_remove.append(track_id)
        
        # Remove timed-out tracks
        for track_id in to_remove:
            track = self.active_tracks.pop(track_id)
            track.active = False
            
            # Move to completed tracks if it meets minimum length
            if len(track.positions) >= self.min_track_length:
                self.completed_tracks.append(track)
                self.total_tracks_completed += 1
                
                logger.debug(
                    f"Track completed: ID={track_id}, "
                    f"duration={track.duration():.1f}s, "
                    f"positions={len(track.positions)}"
                )
            else:
                logger.debug(
                    f"Track discarded (too short): ID={track_id}, "
                    f"positions={len(track.positions)}"
                )
    
    def get_track(self, track_id: int) -> Optional[Track]:
        """Get track by ID."""
        return self.active_tracks.get(track_id)
    
    def get_all_active_tracks(self) -> List[Track]:
        """Get all active tracks."""
        return list(self.active_tracks.values())
    
    def get_tracks_by_class(self, class_name: str) -> List[Track]:
        """Get active tracks filtered by class."""
        return [
            track for track in self.active_tracks.values()
            if track.class_name == class_name
        ]
    
    def get_valid_tracks(self) -> List[Track]:
        """Get tracks that meet minimum length requirement."""
        return [
            track for track in self.active_tracks.values()
            if len(track.positions) >= self.min_track_length
        ]
    
    def get_stats(self) -> Dict:
        """Get tracking statistics."""
        class_counts = defaultdict(int)
        for track in self.active_tracks.values():
            class_counts[track.class_name] += 1
        
        return {
            'active_tracks': len(self.active_tracks),
            'completed_tracks': len(self.completed_tracks),
            'total_created': self.total_tracks_created,
            'total_completed': self.total_tracks_completed,
            'by_class': dict(class_counts)
        }
    
    def clear_completed_tracks(self):
        """Clear completed tracks history (to save memory)."""
        count = len(self.completed_tracks)
        self.completed_tracks.clear()
        logger.info(f"Cleared {count} completed tracks from history")
    
    def draw_trajectories(
        self,
        frame: np.ndarray,
        max_points: int = 30,
        thickness: int = 2
    ) -> np.ndarray:
        """
        Draw track trajectories on frame.
        
        Args:
            frame: Input frame
            max_points: Maximum trajectory points to draw
            thickness: Line thickness
            
        Returns:
            Frame with trajectories drawn
        """
        import cv2
        
        annotated = frame.copy()
        
        # Color map for classes
        color_map = {
            'bicycle': (255, 255, 0),
            'car': (0, 255, 0),
            'motorcycle': (0, 165, 255),
            'bus': (0, 0, 255),
            'truck': (255, 0, 255)
        }
        
        for track in self.get_valid_tracks():
            trajectory = track.get_trajectory()
            
            if len(trajectory) < 2:
                continue
            
            color = color_map.get(track.class_name, (255, 255, 255))
            
            # Draw trajectory lines
            points = trajectory[-max_points:]
            for i in range(len(points) - 1):
                cv2.line(annotated, points[i], points[i + 1], color, thickness)
        
        return annotated


def test_track_manager():
    """Test the track manager."""
    manager = TrackManager(track_timeout=5.0, min_track_length=3)
    
    # Simulate detections
    logger.info("Simulating detections...")
    
    # Frame 1: Two vehicles detected
    detections_1 = [
        {'track_id': 1, 'class_id': 2, 'class_name': 'car', 'center': (100, 200)},
        {'track_id': 2, 'class_id': 7, 'class_name': 'truck', 'center': (300, 400)}
    ]
    manager.update(detections_1)
    
    # Frame 2: Same vehicles moved
    detections_2 = [
        {'track_id': 1, 'class_id': 2, 'class_name': 'car', 'center': (110, 205)},
        {'track_id': 2, 'class_id': 7, 'class_name': 'truck', 'center': (310, 405)}
    ]
    manager.update(detections_2)
    
    # Frame 3: Only car visible
    detections_3 = [
        {'track_id': 1, 'class_id': 2, 'class_name': 'car', 'center': (120, 210)}
    ]
    manager.update(detections_3)
    
    # Check stats
    stats = manager.get_stats()
    logger.info(f"Stats: {stats}")
    
    # Get track
    track = manager.get_track(1)
    if track:
        logger.info(f"Track 1: positions={track.get_trajectory()}")
    
    # Simulate timeout
    logger.info("Waiting for timeout...")
    time.sleep(6)
    
    # Update with no detections
    manager.update([])
    
    stats = manager.get_stats()
    logger.info(f"Stats after timeout: {stats}")


if __name__ == "__main__":
    test_track_manager()
