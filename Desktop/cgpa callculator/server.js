import express from "express";
import fetch from "node-fetch";
import dotenv from "dotenv";
import path from "path";
import { fileURLToPath } from "url";

dotenv.config();
const app = express();
const __dirname = path.dirname(fileURLToPath(import.meta.url));

app.use(express.json({ limit: "15mb" }));
app.use(express.static(__dirname)); // serve frontend files

// OCR Proxy — API key never exposed to frontend
app.post("/api/ocr", async (req, res) => {
  try {
    const { base64 } = req.body;
    const apiKey = process.env.GOOGLE_VISION_API_KEY;

    if (!apiKey || apiKey.includes("your_") || apiKey.length < 20) {
      return res.status(500).json({ error: "Google Vision API key not configured" });
    }

    const response = await fetch(
      `https://vision.googleapis.com/v1/images:annotate?key=${apiKey}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          requests: [{
            image: { content: base64 },
            features: [{ type: "TEXT_DETECTION", maxResults: 1 }]
          }]
        })
      }
    );

    const data = await response.json();
    res.json(data);
  } catch (err) {
    res.status(500).json({ error: "OCR failed", detail: err.message });
  }
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`✦ Smart CGPA Calculator running on http://localhost:${PORT}`);
});
