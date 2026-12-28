import { useEffect, useRef, useState } from "react";
import {
  Upload,
  ImagePlus,
  Download,
  Sparkles,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import { isReady, restorePhoto } from "./api";
import "./App.css";

const STATUS_TEXT = {
  checking: "Connecting...",
  ready: "AI Engine Ready",
  offline: "AI Engine Offline",
};

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [restored, setRestored] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("checking");
  const [dragging, setDragging] = useState(false);
  const [strength, setStrength] = useState(100);
  const [usedStrength, setUsedStrength] = useState(100);
  const request = useRef(null);

  useEffect(() => {
    const check = async () =>
      setStatus((await isReady()) ? "ready" : "offline");

    check();
    const timer = setInterval(check, 15000);
    return () => clearInterval(timer);
  }, []);

  // A photo dropped beside the upload box must not replace the page
  useEffect(() => {
    const ignore = (event) => event.preventDefault();
    window.addEventListener("dragover", ignore);
    window.addEventListener("drop", ignore);
    return () => {
      window.removeEventListener("dragover", ignore);
      window.removeEventListener("drop", ignore);
    };
  }, []);

  const handleFile = (selectedFile) => {
    if (!selectedFile) return;

    if (!["image/jpeg", "image/png"].includes(selectedFile.type)) {
      setError("Please select a JPG or PNG image.");
      return;
    }

    if (selectedFile.size > 10 * 1024 * 1024) {
      setError("Image size must be less than 10 MB.");
      return;
    }

    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setRestored(null);
    setError("");
  };

  const restoreImage = async () => {
    if (!file) return;

    const controller = new AbortController();
    request.current = controller;

    setLoading(true);
    setError("");
    setRestored(null);

    try {
      const image = await restorePhoto(file, strength / 100, controller.signal);
      if (controller.signal.aborted) return;
      setRestored(image);
      setUsedStrength(strength);
    } catch (err) {
      if (controller.signal.aborted) return;
      setError(err.message);
    } finally {
      // After a reset, a newer request may already own the loading state
      if (request.current === controller) setLoading(false);
    }
  };

  const reset = () => {
    // Drop a running request so its result cannot appear under another photo
    request.current?.abort();
    request.current = null;
    setLoading(false);
    setStrength(100);

    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(null);
    setPreview(null);
    setRestored(null);
    setError("");
  };

  return (
    <div className="app">
      <header className="navbar">
        <div className="brand">
          <div className="brand-icon">
            <Sparkles size={21} />
          </div>
          <span>
            FaceRestore <strong>AI</strong>
          </span>
        </div>

        <div className={`status ${status}`} role="status">
          <span />
          {STATUS_TEXT[status]}
        </div>
      </header>

      <main className="main">
        <section className="hero">
          <div className="eyebrow">
            <Sparkles size={15} />
            AI-POWERED IMAGE ENHANCEMENT
          </div>

          <h1>
            Bring Your Photos <span>Back to Life.</span>
          </h1>

          <p>
            Restore blurry and low-quality face photos using GFPGAN deep
            learning technology.
          </p>
        </section>

        <section className="workspace">
          <div className="section-heading">
            <div>
              <h2>Image Restoration Studio</h2>
              <p>Upload a photo to begin the restoration process.</p>
            </div>

            {file && (
              <button className="reset-btn" onClick={reset}>
                <RefreshCw size={15} />
                Reset
              </button>
            )}
          </div>

          {!preview ? (
            <label
              className={`upload-area ${dragging ? "dragging" : ""}`}
              onDragOver={() => setDragging(true)}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                setDragging(false);
                handleFile(e.dataTransfer.files[0]);
              }}
            >
              <input
                className="file-input"
                type="file"
                accept="image/png,image/jpeg"
                onChange={(e) => handleFile(e.target.files[0])}
              />

              <div className="upload-icon">
                <ImagePlus size={30} />
              </div>

              <h3>Upload your image</h3>

              <p>
                Drag and drop your image here or{" "}
                <strong>browse files</strong>
              </p>

              <span>
                Supported formats: JPG, PNG · Maximum size: 10 MB
              </span>

              <div className="upload-button">
                <Upload size={17} />
                Choose Image
              </div>
            </label>
          ) : (
            <>
              <div className="image-grid">
                <div className="image-card">
                  <div className="image-card-heading">
                    <span>Original Image</span>
                    <span className="tag">BEFORE</span>
                  </div>

                  <div className="image-frame">
                    <img src={preview} alt="Original uploaded image" />
                  </div>
                </div>

                <div className="image-card">
                  <div className="image-card-heading">
                    <span>Restored Image</span>
                    <span className="tag restored-tag">
                      {restored ? "AFTER" : "RESULT"}
                    </span>
                  </div>

                  <div className="image-frame result-frame">
                    {restored ? (
                      <img
                        src={restored}
                        alt="AI restored image"
                      />
                    ) : (
                      <div className="empty-result">
                        <Sparkles size={30} />
                        <p>Your restored image will appear here.</p>
                      </div>
                    )}
                  </div>
                </div>
              </div>

              <div className="strength">
                <label htmlFor="strength">
                  Restoration strength <strong>{strength}%</strong>
                </label>
                <input
                  id="strength"
                  type="range"
                  min="0"
                  max="100"
                  step="5"
                  value={strength}
                  disabled={loading}
                  onChange={(e) => setStrength(Number(e.target.value))}
                />
                <small>
                  Lower it if the face no longer looks like the same person.
                </small>
              </div>

              {restored && (
                <a
                  className="download-button"
                  href={restored}
                  download="restored-image.png"
                >
                  <Download size={18} />
                  Download Restored Image
                </a>
              )}

              {(!restored || strength !== usedStrength) && (
                <button
                  className="restore-button"
                  onClick={restoreImage}
                  disabled={loading}
                >
                  {loading ? (
                    <>
                      <RefreshCw className="spin" size={18} />
                      Restoring Image...
                    </>
                  ) : (
                    <>
                      <Sparkles size={18} />
                      {restored
                        ? `Restore Again at ${strength}%`
                        : "Restore Image with AI"}
                    </>
                  )}
                </button>
              )}

              {loading && (
                <p className="wait-note">
                  This can take up to a minute, or longer when others are
                  waiting.
                </p>
              )}
            </>
          )}

          {error && (
            <div className="error-message" role="alert">
              {error}
            </div>
          )}
        </section>

        <div className="features">
          <div>
            <Sparkles size={19} />
            <span>
              <strong>AI Restoration</strong>
              <small>GFPGAN deep learning model</small>
            </span>
          </div>

          <div>
            <ShieldCheck size={19} />
            <span>
              <strong>Private Processing</strong>
              <small>Photos are never saved</small>
            </span>
          </div>

          <div>
            <ImagePlus size={19} />
            <span>
              <strong>High Quality</strong>
              <small>Enhanced facial details</small>
            </span>
          </div>
        </div>

        <p className="disclaimer">
          Designed for human face restoration. AI may reconstruct facial
          details that are not present in the original photo.
        </p>
      </main>

      <footer>FaceRestore AI · Powered by GFPGAN</footer>
    </div>
  );
}

export default App;
