"""
Interactive ROI Coordinate Selector
Click on video frame to get coordinates for ROI polygon
Press 'r' to reset, 'q' to quit, 'c' to copy coordinates
"""

import cv2
import numpy as np
import yaml
import subprocess

# Store clicked points
points = []

def mouse_callback(event, x, y, flags, param):
    """Handle mouse clicks to capture coordinates"""
    global points
    
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        print(f"Point {len(points)}: [{x}, {y}]")
        
        # Draw the point
        cv2.circle(param['frame'], (x, y), 5, (0, 255, 0), -1)
        
        # Draw lines between points
        if len(points) > 1:
            cv2.line(param['frame'], 
                    tuple(points[-2]), 
                    tuple(points[-1]), 
                    (0, 255, 255), 2)
        
        # If we have 3+ points, draw polygon
        if len(points) >= 3:
            pts = cv2.polylines(param['frame'].copy(), 
                               [np.array(points)], 
                               True, (255, 0, 0), 2)
            cv2.imshow('ROI Selector', pts)

def main():
    global points
    
    # Load stream config
    with open('configs/stream.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    youtube_url = config['stream']['youtube_url']
    
    print("Getting stream URL from YouTube...")
    result = subprocess.run(
        ['yt-dlp', '-g', youtube_url],
        capture_output=True, text=True
    )
    
    if result.returncode != 0:
        print("Error getting stream URL. Make sure yt-dlp is installed.")
        return
    
    stream_url = result.stdout.strip().split('\n')[0]
    
    # Open video stream
    print("Opening video stream...")
    cap = cv2.VideoCapture(stream_url)
    
    if not cap.isOpened():
        print("Error: Cannot open video stream")
        return
    
    # Read first frame
    ret, frame = cap.read()
    if not ret:
        print("Error: Cannot read frame")
        return
    
    # Resize to match config (1280x720)
    frame = cv2.resize(frame, (1280, 720))
    
    print("\n" + "="*60)
    print("ROI COORDINATE SELECTOR")
    print("="*60)
    print("Instructions:")
    print("  - Click on the video to add points")
    print("  - Press 'r' to reset points")
    print("  - Press 'c' to copy coordinates to clipboard")
    print("  - Press 'q' to quit")
    print("="*60 + "\n")
    
    # Create window and set mouse callback
    cv2.namedWindow('ROI Selector')
    cv2.setMouseCallback('ROI Selector', mouse_callback, {'frame': frame})
    
    while True:
        # Display current frame with points
        display_frame = frame.copy()
        
        # Draw all points
        for i, point in enumerate(points):
            cv2.circle(display_frame, tuple(point), 5, (0, 255, 0), -1)
            cv2.putText(display_frame, str(i+1), 
                       (point[0]+10, point[1]-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw lines between points
        if len(points) > 1:
            for i in range(len(points)-1):
                cv2.line(display_frame, 
                        tuple(points[i]), 
                        tuple(points[i+1]), 
                        (0, 255, 255), 2)
        
        # Draw polygon if 3+ points
        if len(points) >= 3:
            cv2.polylines(display_frame, 
                         [np.array(points)], 
                         True, (255, 0, 0), 2)
        
        # Show instructions on frame
        cv2.putText(display_frame, 
                   f"Points: {len(points)} | r:reset | c:copy | q:quit",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('ROI Selector', display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('r'):
            points = []
            print("\nPoints reset!")
        elif key == ord('c'):
            if len(points) >= 3:
                print("\n" + "="*60)
                print("ROI COORDINATES (copy to counting.yaml):")
                print("="*60)
                print(f"vertices: {points}")
                print("="*60 + "\n")
            else:
                print("\nNeed at least 3 points to create ROI!")
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Print final coordinates
    if len(points) >= 3:
        print("\n" + "="*60)
        print("FINAL ROI COORDINATES:")
        print("="*60)
        print(f"vertices: {points}")
        print("\nCopy this to configs/counting.yaml under roi_regions")
        print("="*60)

if __name__ == "__main__":
    main()
