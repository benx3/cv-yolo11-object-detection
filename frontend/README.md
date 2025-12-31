# Vehicle Counting Dashboard - React Frontend

Modern React dashboard for real-time vehicle counting.

## Features
- ⚡ Vite + React 18
- 🎨 Smooth animations and transitions
- 🔄 Real-time updates (2s interval)
- 📱 Responsive design
- 🎥 MJPEG video stream
- 📊 Live metrics display

## Setup

### Install Dependencies
```bash
cd frontend
npm install
```

### Development
```bash
npm run dev
# Dashboard will run on http://localhost:3000
```

### Build for Production
```bash
npm run build
# Output in frontend/dist/
```

## Tech Stack
- React 18
- Vite
- Vanilla CSS (no frameworks needed)
- Fetch API for backend communication

## API Endpoints
- `GET /counts?window=lifetime` - Get vehicle counts
- `GET /health` - Get system health & FPS
- `GET /video_feed` - MJPEG video stream
