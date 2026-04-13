// OCR Module — Google Vision API (primary) + Tesseract.js (fallback)

/**
 * PRIMARY: Calls Express proxy which uses Google Vision API.
 * Falls back to Tesseract.js if the proxy fails.
 */
export async function extractGradesFromImage(imageFile) {
  const base64 = await fileToBase64(imageFile);

  try {
    const response = await fetch("/api/ocr", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ base64 })
    });

    if (!response.ok) throw new Error(`Server responded with ${response.status}`);

    const data = await response.json();
    if (data.error) throw new Error(data.error);

    if (data.responses && data.responses[0] && data.responses[0].fullTextAnnotation) {
      const rawText = data.responses[0].fullTextAnnotation.text;
      console.log("=== Google Vision RAW TEXT ===");
      console.log(rawText);
      console.log("==============================");
      return parseGradesFromText(rawText);
    }
    throw new Error("No text detected in image");
  } catch (err) {
    console.warn("Google Vision failed, falling back to Tesseract:", err.message);
    return await extractWithTesseract(imageFile);
  }
}

/**
 * FALLBACK: Tesseract.js (browser-side, no API key needed).
 * Preprocesses image for better OCR accuracy on result tables.
 */
async function extractWithTesseract(imageFile) {
  const TesseractModule = await import("https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.esm.min.js");

  // Dynamic import wraps ESM — createWorker may be on default or as named export
  const createWorker = TesseractModule.createWorker || TesseractModule.default?.createWorker || TesseractModule.default;

  if (typeof createWorker !== "function") {
    // Debug: log what keys are available so we can fix if structure changes
    console.error("Tesseract module keys:", Object.keys(TesseractModule));
    if (TesseractModule.default) console.error("default keys:", Object.keys(TesseractModule.default));
    throw new Error("Could not find createWorker in Tesseract.js module");
  }

  // Preprocess: convert to higher-contrast grayscale for better OCR
  const processedBlob = await preprocessImage(imageFile);

  // Create worker — Tesseract.js v5 uses createWorker with language
  const worker = await createWorker("eng");

  const { data: { text } } = await worker.recognize(processedBlob);
  await worker.terminate();

  console.log("=== Tesseract RAW OCR TEXT ===");
  console.log(text);
  console.log("==============================");

  return parseGradesFromText(text);
}

/**
 * Preprocess image for better OCR:
 * - Scale up small images (2x-3x for better character recognition)
 * - Convert to high-contrast black text on white background
 * - Handle maroon/red text common in SRM result pages
 */
async function preprocessImage(imageFile) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");

      // Scale up — small images need 2-3x for Tesseract to read properly
      const scale = Math.max(2, Math.min(3, 3000 / img.width));
      canvas.width = img.width * scale;
      canvas.height = img.height * scale;

      const ctx = canvas.getContext("2d");

      // White background
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // Draw scaled image
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      // Get image data for processing
      const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const data = imageData.data;

      // Convert to binary (black text on white background)
      // SRM results use maroon/dark red text — we need a smart threshold
      for (let i = 0; i < data.length; i += 4) {
        const r = data[i];
        const g = data[i + 1];
        const b = data[i + 2];

        // Weighted luminance
        const gray = r * 0.299 + g * 0.587 + b * 0.114;

        // Detect dark text: anything significantly darker than white background
        // Maroon text (128,0,0) → gray ≈ 38 → clearly dark
        // Normal black text → gray ≈ 0 → clearly dark
        // White background → gray ≈ 255 → clearly light
        // Light gray lines → gray ≈ 200-230 → should be white
        const isDarkText = gray < 160;

        // Also catch colored text that might be light in grayscale
        // (e.g., pure red 255,0,0 → gray = 76 — already caught above)
        // Maroon/dark red with low green+blue channels
        const isColoredText = (r < 180 && g < 100 && b < 100);

        const val = (isDarkText || isColoredText) ? 0 : 255;
        data[i] = val;
        data[i + 1] = val;
        data[i + 2] = val;
        data[i + 3] = 255; // full opacity
      }

      ctx.putImageData(imageData, 0, 0);

      canvas.toBlob((blob) => {
        resolve(blob);
      }, "image/png");
    };
    img.src = URL.createObjectURL(imageFile);
  });
}

/**
 * PARSER: Extract subject codes + grades from raw OCR text.
 * 
 * SRM Valliammai result format (from your image):
 *   S.NO.  CODE-SUBJECT NAME                       SEMESTER  GRADE  RESULT
 *   1      EC3561-DIGITAL COMMUNICATION             5        B      PASS
 *   2      EC3562-TRANSMISSION LINES AND WAVEGUIDES 5        U      RA
 *
 * Key challenges:
 *   - OCR may jumble columns or split across lines
 *   - "A" appears in subject names like "ANALOG", "LABORATORY"  
 *   - "O" appears in "COMMUNICATION", "TECHNOLOGY"
 *   - "B" appears in "EMBEDDED"
 *   - Grades must be distinguished from text context
 */
function parseGradesFromText(text) {
  const lines = text.split("\n").map(l => l.trim()).filter(l => l.length > 0);
  const results = [];
  const seen = new Set();

  // Grade normalization — map non-standard grades + common OCR misreads
  const gradeNormalize = {
    "A-": "A",
    "B-": "B",
    "C+": "C",
    "RA": "U",     // RA = Re-Appear = fail
    "At": "A+",    // Tesseract misread of A+
    "A#": "A+",    // Tesseract misread of A+
    "A1": "A+",    // Tesseract misread of A+
    "Bt": "B+",    // Tesseract misread of B+
    "B#": "B+",    // Tesseract misread of B+
  };

  // Subject code pattern — matches codes like EC3561, MA3321, PEC501, CE3531, PH3223
  const codePattern = /\b([A-Z]{2,4}\d{3,4}[A-Z0-9]?)\b/g;

  // ── Strategy 1: SRM Table Format ────────────────────────
  // Each data row has: NUMBER  CODE-SUBJECTNAME  SEMESTER  GRADE  RESULT
  // The grade is between a semester number and PASS/RA
  for (const line of lines) {
    // Skip header / non-data lines
    if (/S\.?NO|SUBJECT|SEMESTER|RESULT|OFFICE|CONTROLLER|EXAMINATION|NAME\s*:|REGISTER|COURSE|VALLIAMMAI|Autonomous|SRM\s*Nagar|Kattankulathur|End.Semester/i.test(line)) {
      continue;
    }

    // Find subject codes
    const codes = [...line.matchAll(codePattern)].map(m => m[1]);
    if (codes.length === 0) continue;

    // Pattern A: "... SEMESTER_NUM  GRADE  PASS/RA"
    // e.g., "EC3561-DIGITAL COMMUNICATION  5  B  PASS"
    // The grade sits right between a single digit (semester) and PASS/RA/FAIL
    const tableMatch = line.match(/(\d)\s+(O|A\+|A\-|A|B\+|B\-|B|C\+|C|U)\s+(PASS|RA|FAIL)/i);
    if (tableMatch) {
      const grade = tableMatch[2].toUpperCase();
      const code = codes[0];
      if (!seen.has(code)) {
        const normalizedGrade = gradeNormalize[grade] || grade;
        if (isValidGrade(normalizedGrade)) {
          results.push({ code, grade: normalizedGrade });
          seen.add(code);
          continue;
        }
      }
    }

    // Pattern B: Grade right before PASS (with possible extra spaces)
    const passMatch = line.match(/(O|A\+|A\-|A|B\+|B\-|B|C\+|C|U)\s{1,20}(PASS|RA|FAIL)\s*$/i);
    if (passMatch) {
      const grade = passMatch[1].toUpperCase();
      const code = codes[0];
      if (!seen.has(code)) {
        const normalizedGrade = gradeNormalize[grade] || grade;
        if (isValidGrade(normalizedGrade)) {
          results.push({ code, grade: normalizedGrade });
          seen.add(code);
          continue;
        }
      }
    }

    // Pattern C: Grade at the very end of line (after semester number)
    // "EC3561 DIGITAL COMMUNICATION 5 B"
    const endMatch = line.match(/\d\s+(O|A\+|A\-|A|B\+|B\-|B|C\+|C|U)\s*$/i);
    if (endMatch) {
      const grade = endMatch[1].toUpperCase();
      const code = codes[0];
      if (!seen.has(code)) {
        const normalizedGrade = gradeNormalize[grade] || grade;
        if (isValidGrade(normalizedGrade)) {
          results.push({ code, grade: normalizedGrade });
          seen.add(code);
          continue;
        }
      }
    }
  }

  // ── Strategy 2: Aggressive token scan (if Strategy 1 found too few) ──
  if (results.length < 3) {
    for (const line of lines) {
      if (/S\.?NO|SUBJECT|SEMESTER|RESULT|OFFICE|CONTROLLER|EXAMINATION|NAME\s*:|REGISTER|COURSE|VALLIAMMAI|Autonomous/i.test(line)) {
        continue;
      }

      const codes = [...line.matchAll(codePattern)].map(m => m[1]);
      if (codes.length === 0) continue;

      const code = codes[0];
      if (seen.has(code)) continue;

      // Split into tokens, scan from right (grade is usually near end)
      const tokens = line.split(/\s+/);
      for (let i = tokens.length - 1; i >= 0; i--) {
        const token = tokens[i].toUpperCase().replace(/[.,;:]/g, "");

        // Skip PASS/RA/FAIL
        if (["PASS", "RA", "FAIL"].includes(token)) continue;

        // Check if it's a grade or OCR misread
        const normalized = gradeNormalize[token] || token;
        if (isValidGrade(normalized)) {
          // Extra safety: make sure we're not matching a letter from a word
          // "B" at token boundary is safe; "B" inside "EMBEDDED" would be a full token
          // Since we split by whitespace, each token is standalone — this is safe
          results.push({ code, grade: normalized });
          seen.add(code);
          break;
        }
      }
    }
  }

  // ── Strategy 3: Column-separated OCR (last resort) ──
  // If OCR reads the table columns as separate text blocks
  if (results.length < 3) {
    const allCodes = [];
    const allGrades = [];

    for (const line of lines) {
      if (/S\.?NO|SUBJECT|SEMESTER|RESULT|OFFICE|CONTROLLER|EXAMINATION|VALLIAMMAI/i.test(line)) continue;

      // Collect codes
      const codes = [...line.matchAll(codePattern)].map(m => m[1]);
      codes.forEach(c => {
        if (!allCodes.includes(c)) allCodes.push(c);
      });

      // Collect standalone grades
      const tokens = line.split(/\s+/);
      for (const token of tokens) {
        const cleaned = token.toUpperCase().replace(/[.,;:]/g, "");
        if (["PASS", "RA", "FAIL"].includes(cleaned)) continue;
        const normalized = gradeNormalize[cleaned] || cleaned;
        if (isValidGrade(normalized) && cleaned.length <= 2) {
          allGrades.push(normalized);
        }
      }
    }

    // If we can pair codes→grades with matching counts
    if (allCodes.length > 0 && allCodes.length === allGrades.length && results.length < allCodes.length) {
      results.length = 0;
      seen.clear();
      for (let i = 0; i < allCodes.length; i++) {
        const code = allCodes[i];
        const grade = allGrades[i];
        if (!seen.has(code) && isValidGrade(grade)) {
          results.push({ code, grade });
          seen.add(code);
        }
      }
    }
  }

  console.log(`=== PARSED ${results.length} GRADES ===`, results);
  return results;
}

/**
 * Check if grade is a valid Anna University grade.
 */
function isValidGrade(grade) {
  return ["O", "A+", "A", "B+", "B", "C", "U"].includes(grade);
}

/**
 * Convert a File object to base64 string.
 */
function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}
