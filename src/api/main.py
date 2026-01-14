"""
FastAPI Backend
REST API for vehicle counting system.
"""
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from typing import Dict, Optional, List
from pathlib import Path
import cv2
import numpy as np
import asyncio
import os
from loguru import logger
import sys

# Shared state between API and main processing
class SharedState:
    """Shared state for inter-thread communication."""
    
    def __init__(self):
        self.latest_frame: Optional[np.ndarray] = None
        self.count_manager = None
        self.track_manager = None
        self.detector = None
        self.roi_counter = None  # ROI counter for zone-based counting
        self.violation_detector = None  # Violation detector for parking violations
        self.is_running = False
        self.fps = 0.0
        self.total_frames_processed = 0


# Global shared state
shared_state = SharedState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    logger.info("FastAPI server starting...")
    yield
    logger.info("FastAPI server shutting down...")


# Create FastAPI app
app = FastAPI(
    title="Vehicle Counting API",
    description="Real-time vehicle detection and counting from YouTube live streams",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for violation images
VIOLATION_DIR = Path("xevipham")
VIOLATION_DIR.mkdir(exist_ok=True)
app.mount("/static/violations", StaticFiles(directory=str(VIOLATION_DIR)), name="violation_images")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "Vehicle Counting System",
        "version": "1.0.0",
        "status": "running" if shared_state.is_running else "idle"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "is_running": shared_state.is_running,
        "fps": shared_state.fps,
        "total_frames": shared_state.total_frames_processed
    }


@app.get("/stats")
async def get_stats():
    """Get counting statistics."""
    if not shared_state.count_manager:
        return JSONResponse(
            status_code=503,
            content={"error": "Count manager not initialized"}
        )
    
    try:
        summary = shared_state.count_manager.get_summary()
        
        # Add tracking stats if available
        if shared_state.track_manager:
            summary['tracking'] = shared_state.track_manager.get_stats()
        
        # Add system stats
        summary['system'] = {
            'fps': shared_state.fps,
            'total_frames': shared_state.total_frames_processed,
            'is_running': shared_state.is_running
        }
        
        return summary
        
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@app.get("/counts")
async def get_counts(window: str = "1m"):
    """
    Get counts for a specific time window.
    
    Args:
        window: Time window ('1m', '5m', '1h', 'lifetime')
    """
    if not shared_state.count_manager:
        return JSONResponse(
            status_code=503,
            content={"error": "Count manager not initialized"}
        )
    
    try:
        # Map window names to seconds
        window_map = {
            '1m': 60,
            '5m': 300,
            '1h': 3600,
            'lifetime': 'lifetime'
        }
        
        if window == 'lifetime':
            counts = shared_state.count_manager.get_lifetime_counts()
        elif window in window_map:
            counts = shared_state.count_manager.get_windowed_counts(window_map[window])
        else:
            return JSONResponse(
                status_code=400,
                content={"error": f"Invalid window: {window}. Use: 1m, 5m, 1h, lifetime"}
            )
        
        # Calculate totals
        total_by_direction = {}
        total_by_class = {}
        grand_total = 0
        
        for direction, class_counts in counts.items():
            total_by_direction[direction] = sum(class_counts.values())
            for class_name, count in class_counts.items():
                total_by_class[class_name] = total_by_class.get(class_name, 0) + count
                grand_total += count
        
        # Debug logging
        logger.debug(f"API /counts response: grand_total={grand_total}, total_by_class={total_by_class}")
        
        return {
            'window': window,
            'by_direction': counts,
            'total_by_direction': total_by_direction,
            'total_by_class': total_by_class,
            'grand_total': grand_total
        }
        
    except Exception as e:
        logger.error(f"Error getting counts: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@app.get("/roi_counts")
async def get_roi_counts():
    """
    Get ROI (Region of Interest) counts - vehicles entering detection zones.
    Returns counts for each region with IN counts by vehicle class.
    """
    if not shared_state.roi_counter:
        return JSONResponse(
            status_code=503,
            content={"error": "ROI counter not initialized"}
        )
    
    try:
        roi_counts = shared_state.roi_counter.get_counts()
        
        # Format response with IN counts
        result = {
            'regions': {},
            'total_by_class': {},
            'grand_total': 0
        }
        
        for region_name, counts in roi_counts.items():
            enter_counts = dict(counts.get('enter', {}))
            region_total = sum(enter_counts.values())
            
            result['regions'][region_name] = {
                'counts': enter_counts,
                'total': region_total
            }
            
            # Aggregate totals across all regions
            for class_name, count in enter_counts.items():
                result['total_by_class'][class_name] = result['total_by_class'].get(class_name, 0) + count
                result['grand_total'] += count
        
        return result
        
    except Exception as e:
        logger.error(f"Error getting ROI counts: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@app.get("/history")
async def get_history():
    """Get count history as time series data."""
    if not shared_state.count_manager:
        return JSONResponse(
            status_code=503,
            content={"error": "Count manager not initialized"}
        )
    
    try:
        df = shared_state.count_manager.get_history_dataframe()
        
        if df.empty:
            return {"data": []}
        
        # Convert to JSON-serializable format
        df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
        data = df.to_dict(orient='records')
        
        return {"data": data}
        
    except Exception as e:
        logger.error(f"Error getting history: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@app.get("/model/info")
async def get_model_info():
    """Get model information."""
    if not shared_state.detector:
        return JSONResponse(
            status_code=503,
            content={"error": "Detector not initialized"}
        )
    
    try:
        info = shared_state.detector.get_model_info()
        return info
        
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


# ===================== VIOLATION GALLERY ENDPOINTS =====================

@app.get("/violations/dates")
async def get_violation_dates():
    """Get list of dates that have violation images."""
    try:
        dates = []
        if VIOLATION_DIR.exists():
            for folder in sorted(VIOLATION_DIR.iterdir(), reverse=True):
                if folder.is_dir():
                    # Count images in folder
                    image_count = len(list(folder.glob("*.jpg")))
                    if image_count > 0:
                        dates.append({
                            "date": folder.name,
                            "count": image_count
                        })
        
        return {"dates": dates}
        
    except Exception as e:
        logger.error(f"Error getting violation dates: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@app.get("/violations/images/{date}")
async def get_violation_images(date: str):
    """Get list of violation images for a specific date."""
    try:
        date_folder = VIOLATION_DIR / date
        
        if not date_folder.exists():
            return {"images": []}
        
        images = []
        for img_file in sorted(date_folder.glob("*.jpg"), reverse=True):
            # Parse filename: classname_trackID_timestamp.jpg
            filename = img_file.stem
            parts = filename.split("_")
            
            if len(parts) >= 3:
                class_name = parts[0]
                track_id = parts[1]
                timestamp = parts[2]
                
                # Format timestamp (HHMMSS -> HH:MM:SS)
                time_str = f"{timestamp[:2]}:{timestamp[2:4]}:{timestamp[4:6]}" if len(timestamp) >= 6 else timestamp
            else:
                class_name = "unknown"
                track_id = "N/A"
                time_str = "N/A"
            
            images.append({
                "filename": img_file.name,
                "url": f"/static/violations/{date}/{img_file.name}",
                "class_name": class_name,
                "track_id": track_id,
                "time": time_str,
                "size_kb": round(img_file.stat().st_size / 1024, 1)
            })
        
        return {
            "date": date,
            "count": len(images),
            "images": images
        }
        
    except Exception as e:
        logger.error(f"Error getting violation images: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@app.delete("/violations/images/{date}/{filename}")
async def delete_violation_image(date: str, filename: str):
    """Delete a specific violation image."""
    try:
        file_path = VIOLATION_DIR / date / filename
        
        if not file_path.exists():
            return JSONResponse(
                status_code=404,
                content={"error": "Image not found"}
            )
        
        file_path.unlink()
        logger.info(f"Deleted violation image: {file_path}")
        
        return {"status": "success", "message": f"Deleted {filename}"}
        
    except Exception as e:
        logger.error(f"Error deleting violation image: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


# ===================== VIDEO STREAM =====================

def generate_video_stream():
    """
    Generate MJPEG video stream at fixed 30 FPS.
    Matches the processing rate for smooth playback.
    """
    import time as sync_time
    
    TARGET_FPS = 30
    FRAME_TIME = 1.0 / TARGET_FPS  # 33.3ms per frame
    last_send_time = sync_time.time()
    
    while True:
        # Rate limit to 30 FPS
        now = sync_time.time()
        elapsed = now - last_send_time
        if elapsed < FRAME_TIME:
            sync_time.sleep(FRAME_TIME - elapsed)
        
        if shared_state.latest_frame is not None:
            last_send_time = sync_time.time()
            
            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', shared_state.latest_frame, 
                                      [cv2.IMWRITE_JPEG_QUALITY, 85])
            
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n'
                       b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' + 
                       frame_bytes + b'\r\n')
        else:
            # No frame yet, small sleep
            sync_time.sleep(0.01)


@app.get("/video_feed")
async def video_feed():
    """MJPEG video stream endpoint."""
    if not shared_state.is_running:
        return JSONResponse(
            status_code=503,
            content={"error": "System not running"}
        )
    
    return StreamingResponse(
        generate_video_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.websocket("/ws/counts")
async def websocket_counts(websocket: WebSocket):
    """WebSocket endpoint for real-time count updates."""
    await websocket.accept()
    logger.info("WebSocket client connected")
    
    try:
        while True:
            if shared_state.count_manager:
                # Send current counts
                summary = shared_state.count_manager.get_summary()
                await websocket.send_json(summary)
            
            # Send updates every second
            await asyncio.sleep(1)
            
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")


@app.post("/control/reset")
async def reset_counts():
    """Reset all counts."""
    if not shared_state.count_manager:
        return JSONResponse(
            status_code=503,
            content={"error": "Count manager not initialized"}
        )
    
    try:
        shared_state.count_manager.reset_all()
        logger.info("Counts reset via API")
        
        return {"status": "success", "message": "All counts reset"}
        
    except Exception as e:
        logger.error(f"Error resetting counts: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the FastAPI server."""
    import uvicorn
    
    logger.info(f"Starting FastAPI server on {host}:{port}")
    
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info"
    )


if __name__ == "__main__":
    run_server()
