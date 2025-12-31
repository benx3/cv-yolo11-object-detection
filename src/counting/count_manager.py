"""
Count Manager
Aggregates and manages vehicle counts with time-based windowing.
"""
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from collections import defaultdict, deque
import time
import pandas as pd
from loguru import logger


class TimeWindow:
    """Represents a time window for count aggregation."""
    
    def __init__(self, duration_seconds: int):
        """
        Initialize time window.
        
        Args:
            duration_seconds: Window duration in seconds
        """
        self.duration = duration_seconds
        self.counts: deque = deque()  # List of (timestamp, direction, class_name) tuples
        
    def add_count(self, direction: str, class_name: str):
        """Add a count event."""
        timestamp = time.time()
        self.counts.append((timestamp, direction, class_name))
        self._cleanup_old_counts()
    
    def _cleanup_old_counts(self):
        """Remove counts outside the time window."""
        cutoff_time = time.time() - self.duration
        
        while self.counts and self.counts[0][0] < cutoff_time:
            self.counts.popleft()
    
    def get_counts(self) -> Dict[str, Dict[str, int]]:
        """Get counts within the current window."""
        self._cleanup_old_counts()
        
        # Aggregate counts
        result = defaultdict(lambda: defaultdict(int))
        
        for timestamp, direction, class_name in self.counts:
            result[direction][class_name] += 1
        
        return dict(result)
    
    def get_total(self) -> int:
        """Get total count in window."""
        return len(self.counts)


class CountManager:
    """Manages vehicle counts with time-based aggregation."""
    
    def __init__(self, time_windows: List[int] = None):
        """
        Initialize count manager.
        
        Args:
            time_windows: List of window durations in seconds (e.g., [60, 300, 3600])
        """
        # Default windows: 1 min, 5 min, 1 hour
        self.time_windows_config = time_windows or [60, 300, 3600]
        
        # Create time windows
        self.windows: Dict[int, TimeWindow] = {
            duration: TimeWindow(duration)
            for duration in self.time_windows_config
        }
        
        # Lifetime counts (never reset)
        self.lifetime_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        
        # Count history for charts
        self.history: List[Dict] = []
        self.history_interval = 60  # Save history every 60 seconds
        self.last_history_save = time.time()
        
        logger.info(
            f"CountManager initialized with windows: "
            f"{[f'{w}s' for w in self.time_windows_config]}"
        )
    
    def add_count(self, direction: str, class_name: str):
        """
        Add a count event.
        
        Args:
            direction: Direction of movement (e.g., 'left_to_right')
            class_name: Vehicle class name (e.g., 'car')
        """
        # Update all time windows
        for window in self.windows.values():
            window.add_count(direction, class_name)
        
        # Update lifetime counts
        self.lifetime_counts[direction][class_name] += 1
        
        # Save to history periodically
        self._maybe_save_history()
        
        # Log with current lifetime total
        lifetime_total = sum(
            sum(class_counts.values()) 
            for class_counts in self.lifetime_counts.values()
        )
        logger.info(
            f"✓ Count added: {class_name} ({direction}) | Lifetime total: {lifetime_total}"
        )
    
    def _maybe_save_history(self):
        """Save current counts to history if interval elapsed."""
        current_time = time.time()
        
        if current_time - self.last_history_save >= self.history_interval:
            # Get current counts from 1-minute window
            window_60s = self.windows[60].get_counts() if 60 in self.windows else {}
            
            # Create history entry
            entry = {
                'timestamp': datetime.now(),
                'counts': window_60s,
                'total': self.windows[60].get_total() if 60 in self.windows else 0
            }
            
            self.history.append(entry)
            self.last_history_save = current_time
            
            # Limit history size (keep last 24 hours at 1-minute intervals = 1440 entries)
            if len(self.history) > 1440:
                self.history = self.history[-1440:]
    
    def get_windowed_counts(self, window_seconds: int) -> Dict[str, Dict[str, int]]:
        """
        Get counts for a specific time window.
        
        Args:
            window_seconds: Window duration in seconds
            
        Returns:
            Counts dictionary: {direction: {class_name: count}}
        """
        if window_seconds in self.windows:
            return self.windows[window_seconds].get_counts()
        else:
            logger.warning(f"Window {window_seconds}s not configured")
            return {}
    
    def get_lifetime_counts(self) -> Dict[str, Dict[str, int]]:
        """Get lifetime counts (all time)."""
        return dict(self.lifetime_counts)
    
    def get_all_counts(self) -> Dict:
        """Get counts for all configured time windows plus lifetime."""
        result = {
            'lifetime': self.get_lifetime_counts()
        }
        
        for duration in self.time_windows_config:
            window_name = self._format_window_name(duration)
            result[window_name] = self.get_windowed_counts(duration)
        
        return result
    
    def _format_window_name(self, seconds: int) -> str:
        """Format window duration as human-readable string."""
        if seconds < 60:
            return f"{seconds}s"
        elif seconds < 3600:
            return f"{seconds // 60}m"
        else:
            return f"{seconds // 3600}h"
    
    def get_summary(self) -> Dict:
        """Get comprehensive count summary."""
        summary = {
            'timestamp': datetime.now().isoformat(),
            'windows': {}
        }
        
        # Add each time window
        for duration in self.time_windows_config:
            window_name = self._format_window_name(duration)
            window_counts = self.get_windowed_counts(duration)
            
            # Calculate totals
            total_by_direction = {}
            total_by_class = defaultdict(int)
            grand_total = 0
            
            for direction, class_counts in window_counts.items():
                total_by_direction[direction] = sum(class_counts.values())
                for class_name, count in class_counts.items():
                    total_by_class[class_name] += count
                    grand_total += count
            
            summary['windows'][window_name] = {
                'by_direction': window_counts,
                'total_by_direction': total_by_direction,
                'total_by_class': dict(total_by_class),
                'grand_total': grand_total
            }
        
        # Add lifetime counts
        lifetime = self.get_lifetime_counts()
        lifetime_total_by_dir = {}
        lifetime_total_by_class = defaultdict(int)
        lifetime_grand_total = 0
        
        for direction, class_counts in lifetime.items():
            lifetime_total_by_dir[direction] = sum(class_counts.values())
            for class_name, count in class_counts.items():
                lifetime_total_by_class[class_name] += count
                lifetime_grand_total += count
        
        summary['lifetime'] = {
            'by_direction': lifetime,
            'total_by_direction': lifetime_total_by_dir,
            'total_by_class': dict(lifetime_total_by_class),
            'grand_total': lifetime_grand_total
        }
        
        return summary
    
    def get_history_dataframe(self) -> pd.DataFrame:
        """Get count history as a pandas DataFrame."""
        if not self.history:
            return pd.DataFrame()
        
        # Convert history to DataFrame
        records = []
        for entry in self.history:
            timestamp = entry['timestamp']
            total = entry['total']
            
            # Flatten counts
            record = {'timestamp': timestamp, 'total': total}
            
            for direction, class_counts in entry['counts'].items():
                for class_name, count in class_counts.items():
                    key = f"{direction}_{class_name}"
                    record[key] = count
            
            records.append(record)
        
        return pd.DataFrame(records).fillna(0)
    
    def reset_windows(self):
        """Reset all time windows (but keep lifetime counts)."""
        for window in self.windows.values():
            window.counts.clear()
        logger.info("Time windows reset")
    
    def reset_all(self):
        """Reset all counts including lifetime."""
        self.reset_windows()
        self.lifetime_counts.clear()
        self.history.clear()
        logger.info("All counts reset")


def test_count_manager():
    """Test the count manager."""
    manager = CountManager(time_windows=[10, 30, 60])
    
    # Simulate counts
    logger.info("Adding test counts...")
    
    for i in range(5):
        manager.add_count("left_to_right", "car")
        manager.add_count("right_to_left", "truck")
        time.sleep(1)
    
    # Get summary
    summary = manager.get_summary()
    logger.info(f"Summary:\n{summary}")
    
    # Get history
    df = manager.get_history_dataframe()
    logger.info(f"History shape: {df.shape}")
    if not df.empty:
        logger.info(f"History:\n{df.head()}")


if __name__ == "__main__":
    test_count_manager()
