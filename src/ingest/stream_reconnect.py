"""
Stream Reconnection Manager
Handles automatic reconnection and failure recovery for YouTube live streams.
"""
import time
from typing import Optional, Callable
from loguru import logger
from .youtube_stream import YouTubeStreamReader


class StreamReconnectManager:
    """Manages stream reconnection with exponential backoff."""
    
    def __init__(
        self,
        stream_reader: YouTubeStreamReader,
        max_retries: int = 10,
        initial_delay: float = 5.0,
        max_delay: float = 300.0,
        backoff_factor: float = 2.0
    ):
        """
        Initialize reconnection manager.
        
        Args:
            stream_reader: YouTubeStreamReader instance
            max_retries: Maximum number of retry attempts
            initial_delay: Initial retry delay in seconds
            max_delay: Maximum retry delay in seconds
            backoff_factor: Exponential backoff multiplier
        """
        self.stream_reader = stream_reader
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.backoff_factor = backoff_factor
        
        self.retry_count = 0
        self.current_delay = initial_delay
        self.total_reconnections = 0
        
        logger.info(f"StreamReconnectManager initialized (max_retries={max_retries})")
    
    def reset_backoff(self):
        """Reset backoff delay to initial value."""
        self.retry_count = 0
        self.current_delay = self.initial_delay
        logger.debug("Backoff reset to initial delay")
    
    def calculate_delay(self) -> float:
        """Calculate next retry delay with exponential backoff."""
        delay = min(
            self.initial_delay * (self.backoff_factor ** self.retry_count),
            self.max_delay
        )
        return delay
    
    def reconnect_with_backoff(self) -> bool:
        """
        Attempt reconnection with exponential backoff.
        
        Returns:
            bool: True if reconnection successful, False otherwise
        """
        while self.retry_count < self.max_retries:
            self.retry_count += 1
            self.current_delay = self.calculate_delay()
            
            logger.warning(
                f"Reconnection attempt {self.retry_count}/{self.max_retries} "
                f"(delay: {self.current_delay:.1f}s)"
            )
            
            # Wait before retry
            time.sleep(self.current_delay)
            
            # Attempt reconnection
            try:
                if self.stream_reader.reconnect():
                    logger.success(f"Reconnection successful after {self.retry_count} attempts")
                    self.total_reconnections += 1
                    self.reset_backoff()
                    return True
                    
            except Exception as e:
                logger.error(f"Reconnection attempt failed: {e}")
        
        logger.error(f"Max reconnection attempts ({self.max_retries}) exceeded")
        return False
    
    def read_frame_with_retry(self, on_reconnect: Optional[Callable] = None):
        """
        Read frame with automatic reconnection on failure.
        
        Args:
            on_reconnect: Optional callback function called after successful reconnection
            
        Returns:
            numpy.ndarray or None: Frame if successful, None if all retries failed
        """
        # Try reading frame multiple times before declaring failure
        max_read_attempts = 3
        
        for attempt in range(max_read_attempts):
            frame = self.stream_reader.read_frame()
            
            if frame is not None:
                # Success - reset retry counter if needed
                if self.retry_count > 0:
                    self.reset_backoff()
                return frame
            
            # Frame read failed - wait a bit before retry
            if attempt < max_read_attempts - 1:
                time.sleep(0.05)  # 50ms between read attempts (fast retry)
        
        # All read attempts failed - now try reconnection
        logger.warning(f"Frame read failed after {max_read_attempts} attempts, initiating reconnection...")
        
        # Check if reader thread is still alive (real problem vs temporary slowdown)
        if self.stream_reader.reader_thread and self.stream_reader.reader_thread.is_alive():
            logger.warning("Reader thread still alive - may be temporary slowdown, giving more time...")
            time.sleep(0.2)  # Give it more time to recover (reduced from 1.0s)
            
            # Try one more time before reconnecting
            frame = self.stream_reader.read_frame()
            if frame is not None:
                logger.warning("Recovered without reconnect")
                return frame
        
        # Thread dead or still no frames - reconnect now
        logger.warning("Initiating full reconnection...")
        
        if self.reconnect_with_backoff():
            # Reconnection successful, restart frame reader thread
            self.stream_reader.start_reading()
            
            # Call callback if provided
            if on_reconnect:
                try:
                    on_reconnect()
                except Exception as e:
                    logger.error(f"Error in reconnect callback: {e}")
            
            # Try reading frame again
            return self.stream_reader.read_frame()
        else:
            # All reconnection attempts failed
            return None
    
    def get_stats(self) -> dict:
        """Get reconnection statistics."""
        return {
            'total_reconnections': self.total_reconnections,
            'current_retry_count': self.retry_count,
            'current_delay': self.current_delay,
            'total_frames': self.stream_reader.frame_count
        }


class ResilientStreamReader:
    """High-level stream reader with built-in resilience."""
    
    def __init__(self, config_path: str = "configs/stream.yaml"):
        """Initialize resilient stream reader."""
        self.stream_reader = YouTubeStreamReader(config_path)
        self.reconnect_manager = StreamReconnectManager(self.stream_reader)
        
        logger.info("ResilientStreamReader initialized")
    
    @property
    def frame_skip(self) -> int:
        """Get frame skip value from underlying stream reader."""
        return self.stream_reader.frame_skip
    
    def start(self) -> bool:
        """Start the stream."""
        # connect() already calls start_reading() internally
        return self.stream_reader.connect()
    
    def read(self):
        """Read frame with automatic reconnection."""
        return self.reconnect_manager.read_frame_with_retry(
            on_reconnect=self._on_reconnect
        )
    
    def _on_reconnect(self):
        """Callback executed after successful reconnection."""
        logger.info("Stream reconnected - resuming processing")
        # Add any state reset logic here if needed
    
    def stop(self):
        """Stop the stream."""
        self.stream_reader.disconnect()
    
    def get_stats(self) -> dict:
        """Get stream statistics."""
        return self.reconnect_manager.get_stats()
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


def test_resilient_reader():
    """Test the resilient stream reader."""
    with ResilientStreamReader() as reader:
        logger.info("Starting resilient stream test...")
        
        for i in range(100):
            frame = reader.read()
            
            if frame is not None:
                logger.info(f"Frame {i+1}: {frame.shape}")
            else:
                logger.error("All retry attempts exhausted")
                break
            
            # Simulate processing delay
            time.sleep(0.033)  # ~30 FPS
        
        stats = reader.get_stats()
        logger.info(f"Stream statistics: {stats}")


if __name__ == "__main__":
    test_resilient_reader()
