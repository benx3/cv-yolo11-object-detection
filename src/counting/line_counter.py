"""
Line Crossing Counter (Bidirectional)
Counts vehicles crossing counting lines in both directions.
"""
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import yaml
import cv2
import numpy as np
from loguru import logger
from ..detection.tracker import Track, TrackManager


class CountingLine:
    """Represents a counting line for vehicle counting."""
    
    def __init__(
        self,
        name: str,
        coords: List[Tuple[int, int]],
        directions: List[str],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 3
    ):
        """
        Initialize counting line.
        
        Args:
            name: Line name/identifier
            coords: Line coordinates [[x1, y1], [x2, y2]]
            directions: List of directions to count (e.g., ["left_to_right", "right_to_left"])
            color: Line color (BGR)
            thickness: Line thickness
        """
        self.name = name
        self.p1 = tuple(coords[0])  # Start point
        self.p2 = tuple(coords[1])  # End point
        self.directions = set(directions)
        self.color = color
        self.thickness = thickness
        
        logger.info(f"Counting line '{name}' created: {self.p1} -> {self.p2}, directions: {directions}")
    
    def crosses_line(
        self,
        prev_pos: Tuple[int, int],
        curr_pos: Tuple[int, int]
    ) -> Tuple[bool, Optional[str]]:
        """
        Check if a trajectory crosses the line and determine direction.
        
        Args:
            prev_pos: Previous position (x, y)
            curr_pos: Current position (x, y)
            
        Returns:
            Tuple of (crossed: bool, direction: str or None)
        """
        def sign(p1, p2, p3):
            """Calculate sign of cross product."""
            return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
        
        # Check if positions are on different sides of the line
        prev_sign = sign(prev_pos, self.p1, self.p2)
        curr_sign = sign(curr_pos, self.p1, self.p2)
        
        # If signs are different, line was crossed
        if prev_sign * curr_sign < 0:
            # Determine direction based on movement
            # For horizontal lines: left-to-right if x increases
            # For vertical lines: top-to-bottom if y increases
            
            dx = curr_pos[0] - prev_pos[0]
            dy = curr_pos[1] - prev_pos[1]
            
            # Determine primary movement direction
            if abs(dx) > abs(dy):
                # Horizontal movement is dominant
                direction = "left_to_right" if dx > 0 else "right_to_left"
            else:
                # Vertical movement is dominant
                direction = "top_to_bottom" if dy > 0 else "bottom_to_top"
            
            logger.info(
                f"🔴 LINE CROSSED! prev={prev_pos}, curr={curr_pos}, "
                f"dx={dx}, dy={dy}, direction={direction}, enabled={self.directions}"
            )
            
            # Only count if this direction is enabled
            if direction in self.directions:
                return True, direction
            else:
                logger.warning(
                    f"Direction '{direction}' not enabled for line '{self.name}'. "
                    f"Enabled: {self.directions}"
                )
        
        return False, None
    
    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Draw the counting line on frame."""
        cv2.line(frame, self.p1, self.p2, self.color, self.thickness)
        
        # Draw line name
        text_pos = (self.p1[0] + 10, self.p1[1] - 10)
        cv2.putText(
            frame,
            self.name,
            text_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            self.color,
            2
        )
        
        return frame


class LineCounter:
    """Manages multiple counting lines and track counting."""
    
    def __init__(
        self,
        track_manager: TrackManager,
        config_path: str = "configs/counting.yaml"
    ):
        """
        Initialize line counter.
        
        Args:
            track_manager: TrackManager instance
            config_path: Path to counting configuration file
        """
        self.track_manager = track_manager
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
        # Vehicle class names (must be set before _initialize_counts)
        self.vehicle_classes = self.config['vehicle_classes']
        
        # Settings
        self.min_track_length = self.config['counting']['min_track_length']
        
        # Create counting lines
        self.lines: List[CountingLine] = []
        self._create_lines()
        
        # Log line positions for debugging
        for line in self.lines:
            logger.info(
                f"Counting line '{line.name}': ({line.p1[0]},{line.p1[1]}) to ({line.p2[0]},{line.p2[1]}), "
                f"color: {line.color}, thickness: {line.thickness}"
            )
        
        # Counting data: {direction: {class_name: count}}
        self.counts: Dict[str, Dict[str, int]] = {}
        self._initialize_counts()
        
        logger.info(
            f"LineCounter initialized with {len(self.lines)} counting lines"
        )
    
    def _load_config(self) -> dict:
        """Load counting configuration from YAML."""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def _create_lines(self):
        """Create counting lines from configuration."""
        for line_config in self.config['counting_lines']:
            if not line_config.get('enabled', True):
                continue
            
            line = CountingLine(
                name=line_config['name'],
                coords=line_config['coords'],
                directions=line_config['directions'],
                color=tuple(line_config.get('line_color', [0, 255, 0])),
                thickness=line_config.get('line_thickness', 3)
            )
            self.lines.append(line)
    
    def _initialize_counts(self):
        """Initialize count dictionaries."""
        # Get all unique directions from all lines
        all_directions = set()
        for line in self.lines:
            all_directions.update(line.directions)
        
        # Initialize counts for each direction
        for direction in all_directions:
            self.counts[direction] = {
                class_name: 0 for class_name in self.vehicle_classes.values()
            }
    
    def update(self, detections: List[Dict]):
        """
        Update counter with new detections.
        
        Args:
            detections: List of detection dicts with track_id, class, center
            
        Returns:
            Dict of new counts: {direction: {class_name: count}}
        """
        # Track new counts in this update
        new_counts = {}
        
        # Update track manager first
        self.track_manager.update(detections)
        
        # Debug: Log number of valid tracks
        valid_tracks = self.track_manager.get_valid_tracks()
        total_tracks = len(self.track_manager.active_tracks)
        
        if valid_tracks:
            already_counted = sum(1 for t in valid_tracks if len(t.counted_directions) > 0)
            not_counted = len(valid_tracks) - already_counted
            
            logger.debug(
                f"Tracks status: Total={total_tracks}, Valid={len(valid_tracks)}, "
                f"AlreadyCounted={already_counted}, NeedCheck={not_counted}"
            )
        
        # Check each valid track for line crossings
        for track in valid_tracks:
            # Need at least 2 positions to detect crossing
            if len(track.positions) < 2:
                logger.debug(
                    f"Track {track.track_id} ({track.class_name}) has only {len(track.positions)} position(s), need 2+"
                )
                continue
            
            # Check RECENT trajectory segments to catch fast-moving vehicles
            # Check ALL positions to ensure we don't miss crossings
            positions = list(track.positions)
            
            # Skip if this track was ALREADY COUNTED (in ANY direction)
            if len(track.counted_directions) > 0:
                logger.debug(f"Skip track {track.track_id} - already counted in {track.counted_directions}")
                continue
            
            # Track if we counted this vehicle in this update
            counted_in_this_update = False
            
            # Check ALL position pairs to catch every crossing
            for i in range(len(positions) - 1):
                if counted_in_this_update:
                    break  # Already counted in this frame, stop checking
                
                prev_pos = positions[i]
                curr_pos = positions[i + 1]
                
                # Check each counting line
                for line in self.lines:
                    crossed, direction = line.crosses_line(prev_pos, curr_pos)
                    
                    if crossed and direction:
                        # Count this vehicle (first time crossing only)
                        # Log detection details for debugging
                        logger.debug(  # Changed to debug
                            f"🚨 CROSSING DETECTED - Track {track.track_id}, "
                            f"Class ID: {track.class_id}, Class Name: '{track.class_name}', "
                            f"Direction: {direction}"
                        )
                        
                        # Increment count
                        self.counts[direction][track.class_name] += 1
                        
                        # Track new count
                        if direction not in new_counts:
                            new_counts[direction] = {}
                        if track.class_name not in new_counts[direction]:
                            new_counts[direction][track.class_name] = 0
                        new_counts[direction][track.class_name] += 1
                        
                        # Mark as counted (prevents future counting)
                        track.mark_counted(direction)
                        
                        logger.warning(  # Warning to show in terminal
                            f"✅ COUNTED! Track {track.track_id} ({track.class_name}) - "
                            f"Line: {line.name}, Direction: {direction}, "
                            f"Position: {curr_pos}, Total: {self.counts[direction][track.class_name]}"
                        )
                        
                        counted_in_this_update = True
                        break  # Exit line loop
        
        # Log final new counts
        if new_counts:
            total_new = sum(sum(class_counts.values()) for class_counts in new_counts.values())
            logger.debug(f"📊 Update complete: {total_new} new vehicles counted. Details: {new_counts}")
        
        return new_counts
    
    def get_counts(self) -> Dict[str, Dict[str, int]]:
        """Get current counts by direction and class."""
        return self.counts.copy()
    
    def get_total_by_direction(self) -> Dict[str, int]:
        """Get total counts by direction (all classes combined)."""
        totals = {}
        for direction, class_counts in self.counts.items():
            totals[direction] = sum(class_counts.values())
        return totals
    
    def get_total_by_class(self) -> Dict[str, int]:
        """Get total counts by class (all directions combined)."""
        totals = {class_name: 0 for class_name in self.vehicle_classes.values()}
        
        for direction_counts in self.counts.values():
            for class_name, count in direction_counts.items():
                totals[class_name] += count
        
        return totals
    
    def get_grand_total(self) -> int:
        """Get grand total of all vehicles counted."""
        total = 0
        for direction_counts in self.counts.values():
            total += sum(direction_counts.values())
        return total
    
    def draw_lines(self, frame: np.ndarray) -> np.ndarray:
        """Draw all counting lines on frame."""
        for line in self.lines:
            frame = line.draw(frame)
        return frame
    
    def draw_trajectories(self, frame: np.ndarray) -> np.ndarray:
        """Draw vehicle trajectories for debugging."""
        # Draw trajectories of valid tracks
        for track in self.track_manager.get_valid_tracks():
            if len(track.positions) < 2:
                continue
            
            # Draw trajectory line
            points = list(track.positions)
            for i in range(len(points) - 1):
                cv2.line(frame, points[i], points[i+1], (255, 0, 255), 2)
            
            # Draw current position as circle
            if points:
                curr_pos = points[-1]
                cv2.circle(frame, curr_pos, 5, (0, 0, 255), -1)
                
                # Draw track ID
                cv2.putText(
                    frame,
                    f"ID:{track.track_id}",
                    (curr_pos[0] + 10, curr_pos[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 255),
                    2
                )
        
        return frame
    
    def draw_counts(self, frame: np.ndarray) -> np.ndarray:
        """Draw count statistics on frame."""
        y_offset = 30
        
        # Get total counts by class (sum of both directions)
        total_by_class = self.get_total_by_class()
        
        # Draw background for better readability
        overlay = frame.copy()
        # Calculate height based on ALL vehicle classes (show 0 counts too)
        bg_height = 30 + len(total_by_class) * 35 + 10
        cv2.rectangle(overlay, (10, 10), (280, bg_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw counts by vehicle class - show ALL classes
        idx = 0
        for class_name, count in total_by_class.items():
            y_pos = y_offset + idx * 35
            
            # Class name and count
            text = f"{class_name.title()}: {count}"
            cv2.putText(
                frame,
                text,
                (20, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )
            idx += 1
        
        return frame
    
    def reset_counts(self):
        """Reset all counts to zero."""
        self._initialize_counts()
        logger.info("All counts reset to zero")
    
    def get_summary(self) -> Dict:
        """Get complete counting summary."""
        return {
            'by_direction': self.get_counts(),
            'total_by_direction': self.get_total_by_direction(),
            'total_by_class': self.get_total_by_class(),
            'grand_total': self.get_grand_total(),
            'track_stats': self.track_manager.get_stats()
        }


def test_line_counter():
    """Test the line counter."""
    from ..detection.tracker import TrackManager
    
    # Create track manager and line counter
    track_manager = TrackManager()
    counter = LineCounter(track_manager)
    
    # Simulate detections
    logger.info("Simulating vehicle crossing...")
    
    # Vehicle moving left to right
    positions = [(100, 540), (200, 540), (300, 540), (400, 540), (500, 540)]
    
    for i, pos in enumerate(positions):
        detections = [
            {'track_id': 1, 'class_id': 2, 'class_name': 'car', 'center': pos}
        ]
        counter.update(detections)
        logger.info(f"Frame {i+1}: position={pos}")
    
    # Get summary
    summary = counter.get_summary()
    logger.info(f"Counting summary: {summary}")
    
    # Vehicle moving right to left
    logger.info("\nSimulating vehicle moving right to left...")
    positions = [(1800, 540), (1700, 540), (1600, 540), (1500, 540)]
    
    for i, pos in enumerate(positions):
        detections = [
            {'track_id': 2, 'class_id': 7, 'class_name': 'truck', 'center': pos}
        ]
        counter.update(detections)
        logger.info(f"Frame {i+1}: position={pos}")
    
    # Final summary
    summary = counter.get_summary()
    logger.info(f"\nFinal summary: {summary}")


if __name__ == "__main__":
    test_line_counter()
