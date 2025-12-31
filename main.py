"""
Main Application Entry Point
Orchestrates all components: stream ingestion, detection, tracking, counting, and serving.
"""
import sys
import threading
import time
import signal
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
from loguru import logger

# Configure logger
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
    level="WARNING"  # Only show warnings/errors in terminal for performance
)
logger.add(
    "logs/vehicle_counting_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="7 days",
    level="INFO"  # Keep INFO in file for debugging
)

# Import modules
from src.ingest import ResilientStreamReader
from src.detection import VehicleDetector, TrackManager
from src.counting import LineCounter, CountManager
from src.api.main import shared_state, run_server


class VehicleCountingSystem:
    """Main system orchestrator."""
    
    def __init__(self):
        """Initialize the vehicle counting system."""
        logger.info("=" * 80)
        logger.info("VEHICLE COUNTING SYSTEM - INITIALIZING")
        logger.info("=" * 80)
        
        # Components
        self.stream_reader: Optional[ResilientStreamReader] = None
        self.detector: Optional[VehicleDetector] = None
        self.track_manager: Optional[TrackManager] = None
        self.line_counter: Optional[LineCounter] = None
        self.count_manager: Optional[CountManager] = None
        
        # Control flags
        self.running = False
        self.processing_thread: Optional[threading.Thread] = None
        self.api_thread: Optional[threading.Thread] = None
        
        # Performance metrics
        self.fps = 0.0
        self.frame_count = 0
        self.last_fps_update = time.time()
        
        # Initialize components
        self._initialize_components()
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        logger.success("System initialized successfully")
    
    def _initialize_components(self):
        """Initialize all system components."""
        try:
            # 1. Stream reader
            logger.info("Initializing stream reader...")
            self.stream_reader = ResilientStreamReader("configs/stream.yaml")
            
            # 2. Detector
            logger.info("Initializing YOLO detector...")
            self.detector = VehicleDetector("configs/model.yaml")
            
            # 3. Track manager
            logger.info("Initializing track manager...")
            self.track_manager = TrackManager(
                track_timeout=30.0,
                min_track_length=1  # Reduced to count vehicles faster
            )
            
            # 4. Count manager
            logger.info("Initializing count manager...")
            self.count_manager = CountManager(time_windows=[60, 300, 3600])
            
            # 5. Line counter
            logger.info("Initializing line counter...")
            self.line_counter = LineCounter(
                track_manager=self.track_manager,
                config_path="configs/counting.yaml"
            )
            
            # Share state with API
            shared_state.detector = self.detector
            shared_state.track_manager = self.track_manager
            shared_state.count_manager = self.count_manager
            
        except Exception as e:
            logger.error(f"Failed to initialize components: {e}")
            raise
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        logger.warning(f"Received signal {signum}, shutting down...")
        self.stop()
        sys.exit(0)
    
    def _process_frames(self):
        """Main frame processing loop (runs in separate thread)."""
        logger.info("Frame processing thread started")
        
        # Wait for initial buffer (10s + 2s extra = 12s total for very stable playback)
        logger.warning("Waiting for stream buffer (12 seconds)...")
        time.sleep(12.0)
        logger.warning("Starting processing...")
        
        last_process_time = time.time()
        
        try:
            while self.running:
                frame_start = time.time()
                
                # Read frame from stream
                frame = self.stream_reader.read()
                
                if frame is None:
                    time.sleep(0.001)
                    continue
                
                # Debug: Log frame dimensions once
                if self.frame_count == 0:
                    logger.info(f"Frame dimensions: {frame.shape[1]}x{frame.shape[0]}")
                
                # Detect and track vehicles
                results = self.detector.track(frame, persist=True, tracker="bytetrack.yaml")
                
                # Parse detections
                detections = self.detector.parse_detections(results)
                
                # Debug: Log detections with track IDs
                if self.frame_count % 30 == 0 and detections:  # Every 30 frames
                    track_ids = [d.get('track_id') for d in detections if d.get('track_id')]
                    logger.debug(
                        f"Detected {len(detections)} vehicles with {len(track_ids)} track IDs: "
                        f"{[(d['class_name'], d.get('track_id')) for d in detections[:5]]}"
                    )
                
                # Store previous counts BEFORE update
                prev_counts = {
                    direction: dict(class_counts) 
                    for direction, class_counts in self.line_counter.get_counts().items()
                }
                
                # Update line counter (which updates track manager internally)
                new_counts_dict = self.line_counter.update(detections)
                
                # Update count manager with NEW counts from line counter
                # new_counts_dict format: {direction: {class_name: count}}
                if new_counts_dict:
                    for direction, class_counts in new_counts_dict.items():
                        for class_name, count in class_counts.items():
                            # Add each new count to count manager
                            for _ in range(count):
                                self.count_manager.add_count(direction, class_name)
                
                # Draw visualizations - always draw to prevent flicker
                annotated_frame = self.detector.draw_detections(
                    frame,
                    detections,
                    show_track_id=True,
                    show_confidence=False
                )
                
                annotated_frame = self.line_counter.draw_lines(annotated_frame)
                annotated_frame = self.line_counter.draw_counts(annotated_frame)
                
                # Update shared state
                shared_state.latest_frame = annotated_frame
                shared_state.total_frames_processed += 1
                
                # Match FFmpeg input rate (30 FPS) to prevent queue drain/buildup
                target_fps = 30
                frame_time = 1.0 / target_fps
                elapsed = time.time() - frame_start
                sleep_time = frame_time - elapsed
                
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
                # Update FPS
                self.frame_count += 1
                current_time = time.time()
                if current_time - self.last_fps_update >= 1.0:
                    self.fps = self.frame_count / (current_time - self.last_fps_update)
                    shared_state.fps = self.fps
                    self.frame_count = 0
                    self.last_fps_update = current_time
                    
                    # Log stats every 30 seconds (reduced from 10 for performance)
                    if int(current_time) % 30 == 0:
                        summary = self.count_manager.get_summary()
                        lifetime = summary.get('lifetime', {})
                        logger.warning(  # Use warning level to show in terminal
                            f"📊 [STATS] FPS: {self.fps:.1f}, Active tracks: {len(self.track_manager.active_tracks)}, "
                            f"Total counted: {lifetime.get('grand_total', 0)}, "
                            f"By class: {lifetime.get('total_by_class', {})}"
                        )
                
        except Exception as e:
            logger.error(f"Error in processing thread: {e}", exc_info=True)
        finally:
            logger.info("Frame processing thread stopped")
    
    def _run_api_server(self):
        """Run FastAPI server in separate thread."""
        logger.info("Starting API server thread...")
        try:
            run_server(host="0.0.0.0", port=8000)
        except Exception as e:
            logger.error(f"API server error: {e}", exc_info=True)
    
    def start(self):
        """Start the vehicle counting system."""
        if self.running:
            logger.warning("System is already running")
            return
        
        logger.info("=" * 80)
        logger.info("STARTING VEHICLE COUNTING SYSTEM")
        logger.info("=" * 80)
        
        try:
            # Connect to stream
            logger.info("Connecting to YouTube live stream...")
            if not self.stream_reader.start():
                raise RuntimeError("Failed to connect to stream")
            
            logger.success("Stream connected successfully")
            
            # Set running flag
            self.running = True
            shared_state.is_running = True
            
            # Start processing thread
            logger.info("Starting frame processing thread...")
            self.processing_thread = threading.Thread(
                target=self._process_frames,
                name="FrameProcessor",
                daemon=True
            )
            self.processing_thread.start()
            
            # Start API server thread
            logger.info("Starting API server thread...")
            self.api_thread = threading.Thread(
                target=self._run_api_server,
                name="APIServer",
                daemon=True
            )
            self.api_thread.start()
            
            logger.success("=" * 80)
            logger.success("SYSTEM STARTED SUCCESSFULLY")
            logger.success("=" * 80)
            logger.info("API Server: http://localhost:8000")
            logger.info("Streamlit Dashboard: Run 'streamlit run src/dashboard/app.py' in another terminal")
            logger.info("Press Ctrl+C to stop")
            logger.success("=" * 80)
            
            # Keep main thread alive
            while self.running:
                time.sleep(1)
                
                # Print stats periodically
                if int(time.time()) % 60 == 0:  # Every minute
                    summary = self.count_manager.get_summary()
                    lifetime = summary.get('lifetime', {})
                    logger.info(
                        f"[Stats] Total: {lifetime.get('grand_total', 0)}, "
                        f"FPS: {self.fps:.1f}, "
                        f"Active tracks: {len(self.track_manager.active_tracks)}"
                    )
            
        except KeyboardInterrupt:
            logger.info("Received keyboard interrupt")
        except Exception as e:
            logger.error(f"Error starting system: {e}", exc_info=True)
        finally:
            self.stop()
    
    def stop(self):
        """Stop the vehicle counting system."""
        if not self.running:
            return
        
        logger.info("=" * 80)
        logger.info("STOPPING VEHICLE COUNTING SYSTEM")
        logger.info("=" * 80)
        
        self.running = False
        shared_state.is_running = False
        
        # Stop stream
        if self.stream_reader:
            logger.info("Stopping stream reader...")
            self.stream_reader.stop()
        
        # Wait for threads to finish
        if self.processing_thread and self.processing_thread.is_alive():
            logger.info("Waiting for processing thread to finish...")
            self.processing_thread.join(timeout=5)
        
        # Print final statistics
        if self.count_manager:
            summary = self.count_manager.get_summary()
            logger.info("=" * 80)
            logger.info("FINAL STATISTICS")
            logger.info("=" * 80)
            lifetime = summary.get('lifetime', {})
            logger.info(f"Total vehicles counted: {lifetime.get('grand_total', 0)}")
            logger.info(f"By direction: {lifetime.get('total_by_direction', {})}")
            logger.info(f"By class: {lifetime.get('total_by_class', {})}")
            logger.info("=" * 80)
        
        logger.success("System stopped successfully")


def main():
    """Main entry point."""
    # Create logs directory
    Path("logs").mkdir(exist_ok=True)
    
    # Create and start system
    system = VehicleCountingSystem()
    system.start()


if __name__ == "__main__":
    main()
