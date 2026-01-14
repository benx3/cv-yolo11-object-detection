import { useState, useEffect } from 'react'

const API_BASE = 'http://localhost:8000'

const vehicleIcons = {
  car: '🚗',
  motorcycle: '🏍️',
  bus: '🚌',
  truck: '🚚',
  bicycle: '🚲',
  unknown: '❓'
}

function ViolationGallery({ onBack }) {
  const [dates, setDates] = useState([])
  const [selectedDate, setSelectedDate] = useState(null)
  const [images, setImages] = useState([])
  const [loading, setLoading] = useState(true)
  const [selectedImage, setSelectedImage] = useState(null)

  // Fetch available dates
  useEffect(() => {
    const fetchDates = async () => {
      try {
        const res = await fetch(`${API_BASE}/violations/dates`)
        if (res.ok) {
          const data = await res.json()
          setDates(data.dates)
          // Auto-select first date if available
          if (data.dates.length > 0) {
            setSelectedDate(data.dates[0].date)
          }
        }
      } catch (error) {
        console.error('Error fetching dates:', error)
      } finally {
        setLoading(false)
      }
    }
    fetchDates()
  }, [])

  // Fetch images when date changes
  useEffect(() => {
    if (!selectedDate) return

    const fetchImages = async () => {
      setLoading(true)
      try {
        const res = await fetch(`${API_BASE}/violations/images/${selectedDate}`)
        if (res.ok) {
          const data = await res.json()
          setImages(data.images)
        }
      } catch (error) {
        console.error('Error fetching images:', error)
      } finally {
        setLoading(false)
      }
    }
    fetchImages()
  }, [selectedDate])

  const handleDelete = async (filename) => {
    if (!confirm(`Xóa ảnh ${filename}?`)) return

    try {
      const res = await fetch(`${API_BASE}/violations/images/${selectedDate}/${filename}`, {
        method: 'DELETE'
      })
      if (res.ok) {
        setImages(images.filter(img => img.filename !== filename))
        setSelectedImage(null)
      }
    } catch (error) {
      console.error('Error deleting image:', error)
    }
  }

  return (
    <div className="gallery-container">
      {/* Header */}
      <div className="gallery-header">
        <button className="back-btn" onClick={onBack}>
          ← Quay lại
        </button>
        <h2>🚨 Ảnh Phương Tiện Vi Phạm</h2>
      </div>

      {/* Date selector */}
      <div className="date-selector">
        <label>Chọn ngày:</label>
        <select 
          value={selectedDate || ''} 
          onChange={(e) => setSelectedDate(e.target.value)}
        >
          {dates.length === 0 ? (
            <option value="">Không có dữ liệu</option>
          ) : (
            dates.map(d => (
              <option key={d.date} value={d.date}>
                {d.date} ({d.count} ảnh)
              </option>
            ))
          )}
        </select>
      </div>

      {/* Loading state */}
      {loading && (
        <div className="loading">
          <div className="spinner"></div>
          <p>Đang tải...</p>
        </div>
      )}

      {/* No images */}
      {!loading && images.length === 0 && (
        <div className="no-images">
          <p>📭 Không có ảnh vi phạm nào trong ngày này</p>
        </div>
      )}

      {/* Image grid */}
      {!loading && images.length > 0 && (
        <div className="image-grid">
          {images.map((img) => (
            <div 
              key={img.filename} 
              className="image-card"
              onClick={() => setSelectedImage(img)}
            >
              <img 
                src={`${API_BASE}${img.url}`} 
                alt={img.filename}
                loading="lazy"
              />
              <div className="image-info">
                <span className="vehicle-type">
                  {vehicleIcons[img.class_name] || vehicleIcons.unknown} {img.class_name}
                </span>
                <span className="time">🕐 {img.time}</span>
                <span className="track-id">ID: {img.track_id}</span>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Lightbox modal */}
      {selectedImage && (
        <div className="lightbox" onClick={() => setSelectedImage(null)}>
          <div className="lightbox-content" onClick={(e) => e.stopPropagation()}>
            <button className="close-btn" onClick={() => setSelectedImage(null)}>×</button>
            <img src={`${API_BASE}${selectedImage.url}`} alt={selectedImage.filename} />
            <div className="lightbox-info">
              <h3>
                {vehicleIcons[selectedImage.class_name] || vehicleIcons.unknown} 
                {' '}{selectedImage.class_name.toUpperCase()}
              </h3>
              <p>🕐 Thời gian: {selectedImage.time}</p>
              <p>🔢 Track ID: {selectedImage.track_id}</p>
              <p>📁 File: {selectedImage.filename}</p>
              <p>💾 Kích thước: {selectedImage.size_kb} KB</p>
              <button 
                className="delete-btn"
                onClick={() => handleDelete(selectedImage.filename)}
              >
                🗑️ Xóa ảnh
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default ViolationGallery
