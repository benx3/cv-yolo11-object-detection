"""
YouTube Live Stream Handler
Extracts HLS stream URL using yt-dlp and reads frames using ffmpeg.
"""
import subprocess
import time
import threading
from queue import Queue, Empty
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np
import ffmpeg
from loguru import logger
import yaml


class YouTubeStreamReader:
    """Handles YouTube live stream ingestion with automatic reconnection."""
    
    def __init__(self, config_path: str = "configs/stream.yaml"):
        """Initialize stream reader with configuration."""
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
        self.youtube_url = self.config['stream']['youtube_url']
        self.stream_url: Optional[str] = None
        self.process: Optional[subprocess.Popen] = None
        
        self.width = self.config['stream']['processing']['resize_width']
        self.height = self.config['stream']['processing']['resize_height']
        self.frame_skip = self.config['stream']['processing']['frame_skip']
        
        self.frame_count = 0
        self.last_url_refresh = 0
        self.url_refresh_interval = self.config['stream']['reconnect']['url_refresh_interval']
        
        # Frame queue for smooth playback
        # 150 frames = ~5 seconds buffer at 30fps (large buffer for stability)
        self.frame_queue = Queue(maxsize=150)
        self.reader_thread: Optional[threading.Thread] = None
        self.reading = False
        self.dropped_frames = 0
        
        logger.info(f"Initialized YouTube stream reader for: {self.youtube_url}")
    
    def _load_config(self) -> dict:
        """Load stream configuration from YAML."""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def _get_stream_url(self) -> str:
        """Extract direct stream URL using yt-dlp."""
        logger.info(f"Extracting stream URL from YouTube: {self.youtube_url}")
        
        try:
            # Strategy 1: Use cookies from Chrome browser (bypass bot detection)
            cmd = [
                'yt-dlp', 
                '-g',
                '--cookies-from-browser', 'chrome',  # Use Chrome cookies
                '--extractor-args', 'youtube:player_client=android',  # Use Android client
                self.youtube_url
            ]
            
            logger.info("Attempting to extract stream URL with Chrome cookies...")
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30
            )
            
            # If successful, return URL
            if result.returncode == 0:
                url = result.stdout.strip().split('\n')[0]  # Get first URL
                if url and url.startswith('http'):
                    logger.success(f"Stream URL extracted successfully with cookies")
                    self.last_url_refresh = time.time()
                    return url
            
            # If failed, log error and try fallback
            logger.warning(f"Chrome cookies method failed: {result.stderr[:200]}")
            logger.info("Trying fallback method with Android client only...")
            
            # Strategy 2: Android client without cookies
            cmd_fallback = [
                'yt-dlp', 
                '-g',
                '--extractor-args', 'youtube:player_client=android',
                '--user-agent', 'com.google.android.youtube/17.36.4 (Linux; U; Android 12; GB) gzip',
                '--no-check-certificate',
                self.youtube_url
            ]
            
            result = subprocess.run(
                cmd_fallback,
                capture_output=True,
                text=True,
                check=True,
                timeout=30
            )
            
            url = result.stdout.strip()
            if url:
                logger.success(f"Stream URL extracted with fallback method (length: {len(url)})")
                self.last_url_refresh = time.time()
                return url
            else:
                raise ValueError("Empty URL returned from yt-dlp")
                
        except subprocess.CalledProcessError as e:
            logger.error(f"yt-dlp failed: {e.stderr}")
            logger.error("Please try: 1) Close all Chrome windows, or 2) Use a different YouTube URL")
            raise
        except subprocess.TimeoutExpired:
            logger.error("yt-dlp timeout after 30 seconds")
            raise
        except Exception as e:
            logger.error(f"Failed to extract stream URL: {e}")
            raise
    
    def _should_refresh_url(self) -> bool:
        """Check if stream URL needs to be refreshed."""
        elapsed = time.time() - self.last_url_refresh
        return elapsed > self.url_refresh_interval
    
    def _start_ffmpeg_process(self) -> subprocess.Popen:
        """Start ffmpeg process to read stream frames."""
        logger.info("Starting ffmpeg process...")
        
        try:
            process = (
                ffmpeg
                .input(
                    self.stream_url, 
                    **{
                        'loglevel': 'warning',  # Show warnings to debug
                        'fflags': 'nobuffer',   # Disable input buffering
                        'flags': 'low_delay'    # Low latency mode
                    }
                )
                .output(
                    'pipe:', 
                    format='rawvideo', 
                    pix_fmt='bgr24', 
                    s=f'{self.width}x{self.height}'
                )
                .run_async(pipe_stdout=True, pipe_stderr=True)
            )
            logger.success("FFmpeg process started successfully")
            return process
            
        except Exception as e:
            logger.error(f"Failed to start ffmpeg: {e}")
            raise
    
    def connect(self) -> bool:
        """Connect to YouTube live stream."""
        max_attempts = self.config['stream']['reconnect']['max_attempts']
        retry_delay = self.config['stream']['reconnect']['retry_delay']
        
        for attempt in range(1, max_attempts + 1):
            try:
                logger.info(f"Connection attempt {attempt}/{max_attempts}")
                
                # Get stream URL
                self.stream_url = self._get_stream_url()
                
                # Start ffmpeg process
                self.process = self._start_ffmpeg_process()
                
                # Start background frame reader thread
                self.start_reading()
                
                # Wait for buffer to fill (10 seconds for very stable playback)
                logger.info("Buffering frames for 10 seconds...")
                time.sleep(10.0)
                
                # Test read one frame
                frame = self.read_frame()
                if frame is not None:
                    logger.success(f"Successfully connected to stream (buffer size: {self.frame_queue.qsize()})")
                    return True
                else:
                    raise ValueError("Failed to read test frame")
                    
            except Exception as e:
                logger.warning(f"Attempt {attempt} failed: {e}")
                
                if self.process:
                    self.process.kill()
                    self.process = None
                
                if attempt < max_attempts:
                    logger.info(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                else:
                    logger.error("Max connection attempts reached")
                    return False
        
        return False
    
    def _frame_reader_worker(self):
        """Background thread that continuously reads frames from FFmpeg."""
        logger.info("Frame reader thread started")
        frame_size = self.width * self.height * 3
        
        while self.reading and self.process:
            try:
                # Read raw frame
                raw_frame = self.process.stdout.read(frame_size)
                
                if len(raw_frame) != frame_size:
                    # Check FFmpeg stderr for errors
                    if self.process.stderr:
                        stderr = self.process.stderr.read().decode('utf-8', errors='ignore')
                        if stderr:
                            logger.error(f"FFmpeg error: {stderr}")
                    
                    logger.warning(f"Stream ended or incomplete frame: got {len(raw_frame)}/{frame_size} bytes")
                    break
                
                # Convert to numpy
                frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((self.height, self.width, 3))
                # Make frame writable for OpenCV operations
                frame = np.ascontiguousarray(frame, dtype=np.uint8)
                
                # Add frame to queue - block if needed (smooth playback priority)
                try:
                    # Try non-blocking first
                    self.frame_queue.put_nowait(frame)
                except:
                    # Queue full - wait a bit then drop oldest and add new
                    time.sleep(0.01)  # Small delay
                    try:
                        self.frame_queue.get_nowait()  # Drop 1 old
                        self.frame_queue.put_nowait(frame)
                        self.dropped_frames += 1
                    except:
                        pass  # Skip if still can't add
                        
            except Exception as e:
                if self.reading:
                    logger.error(f"Frame reader error: {e}")
                break
        
        logger.info("Frame reader thread stopped")
    
    def start_reading(self):
        """Start background thread to read frames."""
        if self.reader_thread and self.reader_thread.is_alive():
            return
        
        self.reading = True
        self.reader_thread = threading.Thread(target=self._frame_reader_worker, daemon=True)
        self.reader_thread.start()
        logger.info("Started background frame reading")
    
    def read_frame(self) -> Optional[np.ndarray]:
        """Read next frame from queue."""
        if not self.process:
            logger.warning("No active ffmpeg process")
            return None
        
        try:
            # Get next frame from queue (don't skip - causes jerky motion)
            frame = self.frame_queue.get(timeout=2.0)
            self.frame_count += 1
            
            # Check if URL needs refresh
            if self._should_refresh_url():
                logger.info("Stream URL approaching expiration, will reconnect on next failure")
            
            return frame
            
        except Empty:
            return None
        except Exception as e:
            logger.error(f"Error reading frame: {e}")
            return None

    
    def reconnect(self) -> bool:
        """Reconnect to stream (e.g., after URL expiration)."""
        logger.info("Reconnecting to stream...")
        self.disconnect()
        return self.connect()
    
    def disconnect(self):
        """Disconnect from stream and cleanup resources."""
        logger.info("Disconnecting from stream...")
        
        # Stop reader thread
        self.reading = False
        if self.reader_thread:
            self.reader_thread.join(timeout=2.0)
            self.reader_thread = None
        
        # Clear queue
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except:
                break
        
        if self.process:
            self.process.kill()
            self.process.wait(timeout=5)
            self.process = None
        
        logger.success("Disconnected from stream")
    
    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.disconnect()


def test_stream_reader():
    """Test the stream reader with a sample YouTube URL."""
    reader = YouTubeStreamReader()
    
    if reader.connect():
        logger.info("Testing frame reading...")
        
        for i in range(10):
            frame = reader.read_frame()
            if frame is not None:
                logger.info(f"Frame {i+1}: shape={frame.shape}, dtype={frame.dtype}")
                
                # Display frame (optional)
                cv2.imshow('YouTube Stream', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                logger.error(f"Failed to read frame {i+1}")
                break
        
        cv2.destroyAllWindows()
        reader.disconnect()
    else:
        logger.error("Failed to connect to stream")


if __name__ == "__main__":
    test_stream_reader()
