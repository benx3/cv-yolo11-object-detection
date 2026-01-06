"""
Main Application Entry Point
Orchestrates all components: stream ingestion, detection, tracking, counting, and serving.

Architecture: Producer/Consumer with shared frame buffer
- Thread 1 (Capture): Read frames from stream → shared variable
- Thread 2 (Inference): YOLO detection → output_buffer  
- Thread 3 (Output): Fixed FPS streaming to clients
"""
import sys
import threading
import time
import signal
from collections import deque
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
from src.counting import LineCounter, ROICounter, ViolationDetector, CountManager
from src.api.main import shared_state, run_server


class VehicleCountingSystem:
    """Main system orchestrator with Producer/Consumer architecture."""
    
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
        self.roi_counter: Optional[ROICounter] = None
        self.violation_detector: Optional[ViolationDetector] = None
        self.count_manager: Optional[CountManager] = None
        
        # === FRAME BUFFER: Large deque for smooth playback ===
        # 600 frames = ~20 seconds buffer at 30 FPS
        # Video will be 15-20s behind live, but SMOOTH
        self.frame_buffer = deque(maxlen=600)
        self.buffer_lock = threading.Lock()
        
        # Output buffer: processed frame for streaming
        self.output_frame = None
        self.output_lock = threading.Lock()
        
        # Control flags
        self.running = False
        self.capture_thread: Optional[threading.Thread] = None
        self.inference_thread: Optional[threading.Thread] = None
        self.output_thread: Optional[threading.Thread] = None
        self.api_thread: Optional[threading.Thread] = None
        
        # Performance metrics
        self.capture_fps = 0.0
        self.inference_fps = 0.0
        self.output_fps = 0.0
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
            
            # 6. ROI counter
            logger.info("Initializing ROI counter...")
            import yaml
            with open("configs/counting.yaml", 'r', encoding='utf-8') as f:
                counting_config = yaml.safe_load(f)
            self.roi_counter = ROICounter(counting_config)
            
            # 7. Violation detector
            logger.info("Initializing violation detector...")
            self.violation_detector = ViolationDetector(counting_config)
            
            # Check which counting method is enabled
            self.line_counter_enabled = any(
                line.get('enabled', True) 
                for line in counting_config.get('counting_lines', [])
            )
            self.roi_counter_enabled = any(
                roi.get('enabled', True) 
                for roi in counting_config.get('roi_regions', [])
            )
            self.violation_enabled = any(
                vz.get('enabled', True)
                for vz in counting_config.get('violation_zones', [])
            )
            
            logger.info(f"Line Counter: {'ENABLED' if self.line_counter_enabled else 'DISABLED'}")
            logger.info(f"ROI Counter: {'ENABLED' if self.roi_counter_enabled else 'DISABLED'}")
            logger.info(f"Violation Detector: {'ENABLED' if self.violation_enabled else 'DISABLED'}")
            
            # Share state with API
            shared_state.detector = self.detector
            shared_state.track_manager = self.track_manager
            shared_state.count_manager = self.count_manager
            shared_state.roi_counter = self.roi_counter  # Share ROI counter for API
            
        except Exception as e:
            logger.error(f"Failed to initialize components: {e}")
            raise
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        logger.warning(f"Received signal {signum}, shutting down...")
        self.stop()
        sys.exit(0)
    
    def _capture_thread_func(self):
        """
        Thread 1: Capture frames from stream.
        - Runs at stream speed (~30 FPS)
        - Appends frames to buffer (deque auto-drops old if full)
        """
        logger.info("Capture thread started")
        capture_count = 0
        last_fps_time = time.time()
        
        try:
            while self.running:
                # Read frame (this is paced by the stream's queue)
                frame = self.stream_reader.read()
                
                if frame is None:
                    time.sleep(0.001)
                    continue
                
                # Append to buffer (deque maxlen auto-drops oldest if full)
                with self.buffer_lock:
                    self.frame_buffer.append(frame)
                
                # Update capture FPS
                capture_count += 1
                now = time.time()
                if now - last_fps_time >= 1.0:
                    self.capture_fps = capture_count / (now - last_fps_time)
                    # Log buffer status
                    buffer_size = len(self.frame_buffer)
                    buffer_seconds = buffer_size / 30.0
                    logger.warning(f"📥 Capture: {self.capture_fps:.1f} FPS, Buffer: {buffer_size} frames ({buffer_seconds:.1f}s)")
                    capture_count = 0
                    last_fps_time = now
                    
        except Exception as e:
            logger.error(f"Capture thread error: {e}", exc_info=True)
        finally:
            logger.info("Capture thread stopped")
    
    def _inference_thread_func(self):
        """
        Thread 2: YOLO inference on GPU.
        - Pops frames from buffer (FIFO - oldest first)
        - Runs YOLO every N frames (for performance)
        - Rate-limited at 30 FPS for smooth output
        - Video is 15-20s behind live but SMOOTH
        """
        logger.info("Inference thread started")
        
        # Wait for buffer to fill (10 seconds = 300 frames)
        logger.warning("Waiting for buffer to fill (10 seconds)...")
        time.sleep(10.0)
        logger.warning("Starting inference...")
        
        inference_count = 0
        last_fps_time = time.time()
        last_detections = []
        frame_skip = self.stream_reader.frame_skip
        skip_counter = 0
        
        # Rate limiting: exactly 30 FPS output
        TARGET_FPS = 30.0
        FRAME_TIME = 1.0 / TARGET_FPS  # ~33.3ms per frame
        
        try:
            while self.running:
                frame_start = time.time()
                
                # Get oldest frame from buffer (FIFO)
                frame = None
                with self.buffer_lock:
                    if len(self.frame_buffer) > 0:
                        frame = self.frame_buffer.popleft()
                
                if frame is None:
                    # Buffer empty, wait a bit
                    time.sleep(0.01)
                    continue
                
                # YOLO runs every N frames for performance
                skip_counter += 1
                run_yolo = (skip_counter >= frame_skip)
                
                if run_yolo:
                    skip_counter = 0
                    # Run YOLO detection
                    results = self.detector.track(frame, persist=True, tracker="bytetrack.yaml")
                    detections = self.detector.parse_detections(results)
                    last_detections = detections
                    
                    # Only update counters when YOLO runs
                    new_counts_dict = self.line_counter.update(detections)
                    self.roi_counter.update(detections)
                    self.violation_detector.update(detections)
                    
                    if new_counts_dict:
                        for direction, class_counts in new_counts_dict.items():
                            for class_name, count in class_counts.items():
                                for _ in range(count):
                                    self.count_manager.add_count(direction, class_name)
                else:
                    detections = last_detections
                
                # Draw visualizations on EVERY frame (smooth video)
                if self.roi_counter_enabled:
                    frame = self.roi_counter.draw_regions(frame)
                    frame = self.roi_counter.draw_counts(frame, position=(10, 30))
                    frame = self.line_counter.draw_lines(frame)
                    annotated_frame = self.detector.draw_detections(
                        frame, detections, show_track_id=True, show_confidence=False
                    )
                elif self.line_counter_enabled:
                    frame = self.line_counter.draw_lines(frame)
                    frame = self.line_counter.draw_counts(frame)
                    annotated_frame = self.detector.draw_detections(
                        frame, detections, show_track_id=True, show_confidence=False
                    )
                else:
                    frame = self.line_counter.draw_lines(frame)
                    frame = self.roi_counter.draw_regions(frame)
                    annotated_frame = self.detector.draw_detections(
                        frame, detections, show_track_id=True, show_confidence=False
                    )
                
                if self.violation_enabled:
                    annotated_frame = self.violation_detector.draw_zones(annotated_frame)
                    annotated_frame = self.violation_detector.draw_violations(
                        annotated_frame, position=(10, 500)
                    )
                
                # Update output buffer
                shared_state.latest_frame = annotated_frame
                shared_state.total_frames_processed += 1
                
                # === RATE LIMITING: Ensure ~30 FPS output ===
                process_time = time.time() - frame_start
                sleep_time = FRAME_TIME - process_time
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
                # Update inference FPS
                inference_count += 1
                now = time.time()
                if now - last_fps_time >= 1.0:
                    self.inference_fps = inference_count / (now - last_fps_time)
                    shared_state.fps = self.inference_fps
                    inference_count = 0
                    last_fps_time = now
                    
                    # Log stats every 30 seconds
                    if int(now) % 30 == 0:
                        summary = self.count_manager.get_summary()
                        lifetime = summary.get('lifetime', {})
                        logger.warning(
                            f"📊 [STATS] Capture: {self.capture_fps:.1f} FPS, "
                            f"Inference: {self.inference_fps:.1f} FPS, "
                            f"Total: {lifetime.get('grand_total', 0)}"
                        )
                        
        except Exception as e:
            logger.error(f"Inference thread error: {e}", exc_info=True)
        finally:
            logger.info("Inference thread stopped")
    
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
            
            # Start Thread 1: Capture
            logger.info("Starting capture thread...")
            self.capture_thread = threading.Thread(
                target=self._capture_thread_func,
                name="CaptureThread",
                daemon=True
            )
            self.capture_thread.start()
            
            # Start Thread 2: Inference
            logger.info("Starting inference thread...")
            self.inference_thread = threading.Thread(
                target=self._inference_thread_func,
                name="InferenceThread",
                daemon=True
            )
            self.inference_thread.start()
            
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
            logger.info("Architecture: Producer/Consumer with 3 threads")
            logger.info("  - Capture Thread: Stream → Queue (drop old if full)")
            logger.info("  - Inference Thread: Queue → YOLO → Output")
            logger.info("  - API Server: Fixed FPS streaming")
            logger.info("API Server: http://localhost:8000")
            logger.info("Press Ctrl+C to stop")
            logger.success("=" * 80)
            
            # Keep main thread alive
            while self.running:
                time.sleep(1)
                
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
        if self.capture_thread and self.capture_thread.is_alive():
            logger.info("Waiting for capture thread to finish...")
            self.capture_thread.join(timeout=3)
        
        if self.inference_thread and self.inference_thread.is_alive():
            logger.info("Waiting for inference thread to finish...")
            self.inference_thread.join(timeout=3)
        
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
