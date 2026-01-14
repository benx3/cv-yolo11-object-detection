import { useState, useEffect } from 'react'
import './App.css'
import ViolationGallery from './components/ViolationGallery'

const API_BASE = 'http://localhost:8000'
const REFRESH_INTERVAL = 2000 // 2 seconds

const vehicleIcons = {
  bicycle: '🚲',
  car: '🚗',
  motorcycle: '🏍️',
  bus: '🚌',
  truck: '🚚'
}

const vehicleColors = {
  bicycle: 'linear-gradient(135deg, #f093fb 0%, #f5576c 100%)',
  car: 'linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)',
  motorcycle: 'linear-gradient(135deg, #fa709a 0%, #fee140 100%)',
  bus: 'linear-gradient(135deg, #30cfd0 0%, #330867 100%)',
  truck: 'linear-gradient(135deg, #a8edea 0%, #fed6e3 100%)'
}

function App() {
  const [counts, setCounts] = useState({
    grand_total: 0,
    total_by_class: {}
  })
  const [health, setHealth] = useState({ fps: 0, is_running: false })
  const [isOnline, setIsOnline] = useState(true)
  const [lastUpdate, setLastUpdate] = useState(new Date())
  const [currentPage, setCurrentPage] = useState('dashboard') // 'dashboard' or 'violations'
  const [violationCount, setViolationCount] = useState(0)

  useEffect(() => {
    const fetchData = async () => {
      try {
        // Fetch ROI counts (vehicles IN detection zone)
        const countsRes = await fetch(`${API_BASE}/roi_counts`)
        if (countsRes.ok) {
          const data = await countsRes.json()
          setCounts(data)
          setIsOnline(true)
        } else {
          setIsOnline(false)
        }

        // Fetch health
        const healthRes = await fetch(`${API_BASE}/health`)
        if (healthRes.ok) {
          const data = await healthRes.json()
          setHealth(data)
        }

        // Fetch violation count for badge
        const violationsRes = await fetch(`${API_BASE}/violations/dates`)
        if (violationsRes.ok) {
          const data = await violationsRes.json()
          const totalViolations = data.dates.reduce((sum, d) => sum + d.count, 0)
          setViolationCount(totalViolations)
        }

        setLastUpdate(new Date())
      } catch (error) {
        // Silent error - just mark offline
        setIsOnline(false)
      }
    }

    // Initial fetch
    fetchData()

    // Set up interval
    const interval = setInterval(fetchData, REFRESH_INTERVAL)

    return () => clearInterval(interval)
  }, [])

  // Show violation gallery page
  if (currentPage === 'violations') {
    return <ViolationGallery onBack={() => setCurrentPage('dashboard')} />
  }

  return (
    <div className="app">
      {/* Status Badge */}
      <div className="status-badge">
        <span className={`badge ${isOnline ? 'online' : 'offline'} ${isOnline ? 'pulse' : ''}`}>
          <span className="dot"></span> {isOnline ? 'Live' : 'Offline'}
        </span>
      </div>

      {/* Navigation Menu */}
      <nav className="nav-menu">
        <button 
          className={`nav-btn ${currentPage === 'dashboard' ? 'active' : ''}`}
          onClick={() => setCurrentPage('dashboard')}
        >
          📊 Dashboard
        </button>
        <button 
          className={`nav-btn ${currentPage === 'violations' ? 'active' : ''}`}
          onClick={() => setCurrentPage('violations')}
        >
          🚨 Vi Phạm
          {violationCount > 0 && (
            <span className="badge-count">{violationCount}</span>
          )}
        </button>
      </nav>

      <div className="container">
        {/* Header */}
        <header className="header">
          <h1>🚗 Real-Time Vehicle Counting Dashboard</h1>
          <p>Powered by YOLO11 + ByteTrack</p>
        </header>

        {/* Video Feed */}
        <div className="card video-card">
          <div className="video-container">
            <img 
              src={`${API_BASE}/video_feed`} 
              alt="Live Video Feed"
              className="video-stream"
              onError={() => setIsOnline(false)}
            />
          </div>
        </div>

        {/* Total Count */}
        <div className="card">
          <div className="metric-card total-card">
            <div className="vehicle-icon">🚗</div>
            <div className="metric-label">Total Vehicles IN</div>
            <div className="metric-value total-value">{counts.grand_total || 0}</div>
          </div>
        </div>

        {/* Vehicle Classes */}
        <div className="metrics-grid">
          {Object.entries(vehicleIcons).map(([className, icon]) => {
            const count = counts.total_by_class?.[className] || 0
            const color = vehicleColors[className]
            
            return (
              <div key={className} className="card">
                <div className="metric-card" style={{ background: color }}>
                  <div className="vehicle-icon">{icon}</div>
                  <div className="metric-label">
                    {className.charAt(0).toUpperCase() + className.slice(1)}
                  </div>
                  <div className="metric-value">{count}</div>
                </div>
              </div>
            )
          })}
        </div>

        {/* Footer */}
        <footer className="footer">
          <p>
            Last updated: {lastUpdate.toLocaleTimeString()} | 
            FPS: {health.fps?.toFixed(1) || '0.0'} | 
            <a href={`${API_BASE}/video_feed`} target="_blank" rel="noopener noreferrer">
              Open Video in New Tab ↗
            </a>
          </p>
        </footer>
      </div>
    </div>
  )
}

export default App
