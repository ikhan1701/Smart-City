import { useEffect, useState, useRef } from "react";

export default function App() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const canvasRef = useRef(null);

  useEffect(() => {
    let cancelled = false;

    const fetchLatest = async () => {
      try {
        const res = await fetch("http://localhost:5000/latest");
        if (!res.ok) {
          throw new Error(`Request failed with status ${res.status}`);
        }
        const json = await res.json();
        if (!cancelled) {
          setData(json);
          setError(null);
        }
      } catch (err) {
        console.error("Failed to fetch latest frame:", err);
        if (!cancelled) {
          setError(err.message || "Failed to fetch latest frame");
        }
      }
    };

    const interval = setInterval(fetchLatest, 500);

    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, []);

  useEffect(() => {
    if (!data || !data.image) return;

    const img = new Image();
    img.src = `data:image/jpeg;base64,${data.image}`;

    img.onload = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;

      const ctx = canvas.getContext("2d");
      if (!ctx) {
        console.error("Failed to get 2D canvas context");
        setError("Unable to render frame: canvas context unavailable");
        return;
      }

      canvas.width = img.width;
      canvas.height = img.height;

      ctx.drawImage(img, 0, 0);

      // Draw boxes
      const objects = Array.isArray(data.objects) ? data.objects : [];
      objects.forEach(obj => {
        if (!obj || !Array.isArray(obj.box) || obj.box.length < 4) return;
        const [x1, y1, x2, y2] = obj.box;

        ctx.strokeStyle = "lime";
        ctx.lineWidth = 2;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        ctx.fillStyle = "lime";
        ctx.font = "14px Arial";
        ctx.fillText(
          `${obj.label} (${obj.confidence})`,
          x1,
          y1 - 5
        );
      });
    };

    img.onerror = () => {
      console.error("Failed to decode frame image");
      setError("Unable to render frame: image could not be decoded");
    };
  }, [data]);

  return (
    <div style={{ display: "flex", padding: "20px", fontFamily: "Arial" }}>
      <div>
        <h2>📷 Live CCTV</h2>
        <canvas ref={canvasRef} />
      </div>

      <div style={{ marginLeft: "20px", width: "300px" }}>
        <h2>🧠 AI Descriptions</h2>

        {error && (
          <p style={{ color: "red" }} role="alert">
            ⚠️ {error}
          </p>
        )}

        {data?.objects?.length === 0 && <p>No objects detected</p>}

        {data?.objects?.map((obj, i) => (
          <div key={i} style={{
            marginBottom: "10px",
            padding: "10px",
            background: "#111",
            color: "#0f0",
            borderRadius: "8px"
          }}>
            <strong>{obj.label}</strong> ({obj.confidence})
            <p>{obj.description}</p>
          </div>
        ))}

        <h4>Last Update:</h4>
        <p>
          {data?.timestamp
            ? new Date(data.timestamp * 1000).toLocaleTimeString()
            : "N/A"}
        </p>
      </div>
    </div>
  );
}
