import React, { useState, useEffect } from 'react';
import './App.css';
import Auth from './Auth';

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const [token, setToken] = useState(localStorage.getItem('token'));
  const [username, setUsername] = useState(localStorage.getItem('username'));
  const [showHistory, setShowHistory] = useState(false);
  const [history, setHistory] = useState([]);

  useEffect(() => {
    if (token) {
      setUsername(localStorage.getItem('username'));
    }
  }, [token]);

  const handleLoginSuccess = (user, tok) => {
    setUsername(user);
    setToken(tok);
  };

  const handleLogout = () => {
    localStorage.removeItem('token');
    localStorage.removeItem('username');
    setToken(null);
    setUsername(null);
    setShowHistory(false);
  };

  const fetchHistory = async () => {
    try {
      const response = await fetch('http://127.0.0.1:8000/history', {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (!response.ok) throw new Error('Failed to fetch history');
      const data = await response.json();
      setHistory(data);
      setShowHistory(true);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setPrediction(null);
      setError(null);
      setShowHistory(false);
    }
  };

  const handleSubmit = async () => {
    if (!selectedFile) {
      setError("Please select an image first.");
      return;
    }

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const headers = {};
      if (token) {
        headers['Authorization'] = `Bearer ${token}`;
      }

      const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers,
        body: formData,
      });

      if (!response.ok) {
        throw new Error("Prediction failed. Please try again.");
      }

      const data = await response.json();
      setPrediction(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const formatClassName = (name) => {
    return name.replace(/_/g, ' ').replace(/ +/g, ' ').trim();
  };

  return (
    <div className="App">
      <header className="app-header">
        <div className="header-top">
          <div>
            <h1>🌿 Plant Disease Detection</h1>
            <p>Upload a leaf image to detect diseases in Tomato, Potato, or Pepper plants</p>
          </div>
          {username && (
            <div className="user-menu">
              <span>Welcome, {username}</span>
              <button onClick={fetchHistory} className="history-button">My History</button>
              <button onClick={handleLogout} className="logout-button">Logout</button>
            </div>
          )}
        </div>
      </header>

      {!username && <Auth onLoginSuccess={handleLoginSuccess} />}

      {username && !showHistory && (
        <>
          <div className="upload-section">
            <input
              type="file"
              accept="image/*"
              onChange={handleFileChange}
              id="file-input"
              className="file-input"
            />
            <label htmlFor="file-input" className="file-label">
              {selectedFile ? selectedFile.name : "Choose a leaf image"}
            </label>

            {previewUrl && (
              <div className="preview-container">
                <img src={previewUrl} alt="Preview" className="preview-image" />
              </div>
            )}

            <button
              onClick={handleSubmit}
              disabled={loading || !selectedFile}
              className="predict-button"
            >
              {loading ? "Analyzing..." : "Detect Disease"}
            </button>

            {error && <p className="error-message">{error}</p>}
          </div>

          {prediction && (
            <div className="result-section">
              <h2>Result</h2>
              <div className="result-card">
                <p className="predicted-class">
                  {formatClassName(prediction.predicted_class)}
                </p>
                <p className="confidence">
                  Confidence: <strong>{prediction.confidence}%</strong>
                </p>
              </div>

              {prediction.gradcam_image && (
                <div className="gradcam-section">
                  <h3>AI Focus Area (Grad-CAM)</h3>
                  <img
                    src={prediction.gradcam_image}
                    alt="Grad-CAM heatmap"
                    className="gradcam-image"
                  />
                  <p className="gradcam-caption">
                    Highlighted regions show where the AI focused to make its prediction.
                  </p>
                </div>
              )}

              <div className="remedy-info">
                <p className="remedy-description">{prediction.description}</p>
                <div className="treatment-box">
                  <strong>Recommended Action:</strong>
                  <p>{prediction.treatment}</p>
                </div>
              </div>

              <details className="all-predictions">
                <summary>View all class probabilities</summary>
                <ul>
                  {Object.entries(prediction.all_predictions)
                    .sort((a, b) => b[1] - a[1])
                    .map(([className, prob]) => (
                      <li key={className}>
                        {formatClassName(className)}: {prob}%
                      </li>
                    ))}
                </ul>
              </details>
            </div>
          )}
        </>
      )}

      {username && showHistory && (
        <div className="history-section">
          <div className="history-header">
            <h2>My Scan History</h2>
            <button onClick={() => setShowHistory(false)} className="back-button">
              ← Back to Scan
            </button>
          </div>

          {history.length === 0 ? (
            <p className="no-history">No scans yet. Upload a leaf image to get started!</p>
          ) : (
            <ul className="history-list">
              {history.map((scan) => (
                <li key={scan.id} className="history-item">
                  <div className="history-item-main">
                    <span className="history-class">{formatClassName(scan.predicted_class)}</span>
                    <span className="history-confidence">{scan.confidence}%</span>
                  </div>
                  <span className="history-date">
                    {new Date(scan.created_at).toLocaleString()}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}

export default App;