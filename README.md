# Vehicle Counting System - YOLO11

Real-time vehicle detection, classification, and counting from YouTube live streams using YOLO11, ByteTrack, FastAPI, and Streamlit.

## 🚀 Features

- **Real-time vehicle detection** with YOLO11
- **Multi-class vehicle tracking** (cars, trucks, buses, motorcycles, bicycles)
- **Bidirectional counting** (left-to-right, right-to-left)
- **YouTube live stream ingestion** with automatic reconnection
- **REST API** for programmatic access
- **Interactive Streamlit dashboard** with real-time video and statistics
- **Time-windowed analytics** (1 min, 5 min, 1 hour, lifetime)
- **GPU acceleration** (RTX 4060 Ti optimized)

## 📋 Requirements

- Windows 10/11
- Python 3.9+
- NVIDIA GPU (RTX 4060 Ti recommended)
- CUDA Toolkit 12.x
- 16GB+ RAM
- yt-dlp and ffmpeg

## 🛠️ Installation

### 1. Install CUDA and cuDNN

Download and install from NVIDIA:
- [CUDA Toolkit 12.x](https://developer.nvidia.com/cuda-downloads)
- [cuDNN](https://developer.nvidia.com/cudnn)

### 2. Install Python Dependencies

```powershell
# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate

# Install PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
pip install -r requirements.txt
```

### 3. Install FFmpeg and yt-dlp

```powershell
# Using Chocolatey
choco install ffmpeg yt-dlp

# Or download manually from:
# https://www.gyan.dev/ffmpeg/builds/
# https://github.com/yt-dlp/yt-dlp/releases
```

### 4. Download YOLO11 Model

The model will be automatically downloaded on first run, or download manually:

```powershell
# Using Python
python -c "from ultralytics import YOLO; YOLO('yolo11l.pt')"
```

### 5. Configure YouTube Stream

Edit `configs/stream.yaml` and set your YouTube live stream URL:

```yaml
stream:
  youtube_url: "https://youtu.be/sECNGJvGpwA"  # Replace with your URL
```

### 6. Configure Counting Lines

Edit `configs/counting.yaml` to adjust counting line positions based on your video:

```yaml
counting_lines:
  - name: "Main Road"
    coords: [[100, 540], [1820, 540]]  # Adjust coordinates
    directions:
      - "left_to_right"
      - "right_to_left"
```

## 🚦 Usage

### Start the System

Run the main application (starts processing + API server):

```powershell
python main.py
```

### Start the Dashboard

In a **separate terminal**, run the Streamlit dashboard:

```powershell
streamlit run src\dashboard\app.py
```

Then open your browser to: http://localhost:8501

### API Endpoints

- **GET** `/health` - System health check
- **GET** `/stats` - Full statistics
- **GET** `/counts?window=1m` - Counts for specific window (1m/5m/1h/lifetime)
- **GET** `/history` - Historical count data
- **GET** `/video_feed` - MJPEG video stream
- **POST** `/control/reset` - Reset all counts

Example:
```powershell
curl http://localhost:8000/stats
```

## 📊 Dashboard Features

- **Live video stream** with bounding boxes and tracking IDs
- **Real-time count metrics** by direction and vehicle class
- **Interactive charts**:
  - Bar chart: counts by direction and class
  - Pie chart: vehicle class distribution
  - Time series: historical trends
- **Detailed breakdown table**
- **Auto-refresh** with configurable interval
- **Reset counts** button

## 🎯 Configuration

### Model Settings (`configs/model.yaml`)

```yaml
model:
  weights: "yolo11l.pt"  # Use yolo11l for RTX 4060 Ti
  device: 0              # GPU device ID
  half: true             # FP16 inference (2x faster)
  conf_threshold: 0.4
```

### Stream Settings (`configs/stream.yaml`)

```yaml
stream:
  youtube_url: "https://youtu.be/sECNGJvGpwA"
  reconnect:
    max_attempts: 10
    retry_delay: 10
  processing:
    resize_width: 1920   # Keep full HD for RTX 4060 Ti
    resize_height: 1080
```

### Counting Settings (`configs/counting.yaml`)

```yaml
counting_lines:
  - name: "Main Road"
    coords: [[100, 540], [1820, 540]]
    directions: ["left_to_right", "right_to_left"]

vehicle_classes:
  1: "bicycle"
  2: "car"
  3: "motorcycle"
  5: "bus"
  7: "truck"
```

## 📁 Project Structure

```
├── configs/              # YAML configuration files
│   ├── model.yaml
│   ├── stream.yaml
│   ├── counting.yaml
│   └── tracker.yaml
├── src/
│   ├── ingest/          # YouTube stream ingestion
│   ├── detection/       # YOLO11 detection & tracking
│   ├── counting/        # Line counting & analytics
│   ├── api/             # FastAPI backend
│   └── dashboard/       # Streamlit dashboard
├── logs/                # Application logs
├── models/              # YOLO weights (auto-downloaded)
├── main.py              # Main entry point
└── requirements.txt
```

## 🔧 Troubleshooting

### GPU Not Detected

```powershell
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### Stream Connection Fails

- Check YouTube URL is a live stream
- Verify yt-dlp and ffmpeg are in PATH
- Check firewall/network settings

### Low FPS

- Reduce input resolution in `stream.yaml`
- Use smaller model: `yolo11m.pt` or `yolo11s.pt`
- Disable half-precision if causing issues

### Count Inaccuracies

- Adjust counting line position in `counting.yaml`
- Tune `conf_threshold` in `model.yaml`
- Adjust `track_timeout` and `min_track_length`

## 📝 License

MIT License

## 🙏 Acknowledgments

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
- [ByteTrack](https://github.com/ifzhang/ByteTrack)
- [yt-dlp](https://github.com/yt-dlp/yt-dlp)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Streamlit](https://streamlit.io/)
