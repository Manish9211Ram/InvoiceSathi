"""
app/main.py - FastAPI application for Invoice Expense Classification
"""

import os
import pickle
import re
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel


# ── Schemas ──────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    category: str
    confidence: float


# ── Globals ───────────────────────────────────────────────────────────────────

MODEL = None
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "classifier.pkl")


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_model():
    global MODEL
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Please run `python train.py` first."
        )
    with open(MODEL_PATH, "rb") as f:
        MODEL = pickle.load(f)


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    print("Model loaded successfully.")
    yield


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Invoice Expense Classifier",
    description="Classifies invoice text into expense categories using TF-IDF + Logistic Regression.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
def root():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>InvoiceSathi</title>
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
        <style>
            :root {
                --bg-primary: #090d16;
                --bg-secondary: #111827;
                --text-primary: #f8fafc;
                --text-secondary: #94a3b8;
                --accent: #6366f1;
                --accent-gradient: linear-gradient(135deg, #6366f1 0%, #06b6d4 100%);
                --border-color: rgba(255, 255, 255, 0.08);
            }

            * {
                box-sizing: border-box;
                margin: 0;
                padding: 0;
            }

            body {
                font-family: 'Plus Jakarta Sans', 'Outfit', sans-serif;
                background-color: var(--bg-primary);
                background-image: 
                    radial-gradient(circle at 10% 20%, rgba(99, 102, 241, 0.15) 0%, transparent 40%),
                    radial-gradient(circle at 90% 80%, rgba(6, 182, 212, 0.1) 0%, transparent 40%);
                background-attachment: fixed;
                color: var(--text-primary);
                min-height: 100vh;
                display: flex;
                flex-direction: column;
                justify-content: center;
                align-items: center;
                padding: 2rem 1rem;
            }

            .container {
                width: 100%;
                max-width: 650px;
                display: flex;
                flex-direction: column;
                gap: 2rem;
            }

            header {
                text-align: center;
                margin-bottom: 0.5rem;
            }

            .logo-badge {
                display: inline-flex;
                align-items: center;
                gap: 0.5rem;
                background: rgba(99, 102, 241, 0.1);
                border: 1px solid rgba(99, 102, 241, 0.2);
                padding: 0.5rem 1rem;
                border-radius: 9999px;
                color: #818cf8;
                font-size: 0.85rem;
                font-weight: 600;
                letter-spacing: 0.05em;
                text-transform: uppercase;
                margin-bottom: 1rem;
            }

            h1 {
                font-family: 'Outfit', sans-serif;
                font-size: 2.5rem;
                font-weight: 700;
                background: linear-gradient(to right, #ffffff, #cbd5e1);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 0.5rem;
            }

            .subtitle {
                color: var(--text-secondary);
                font-size: 1.05rem;
                font-weight: 400;
            }

            .marquee-container {
                overflow: hidden;
                white-space: nowrap;
                background: rgba(255, 255, 255, 0.02);
                border-top: 1px solid var(--border-color);
                border-bottom: 1px solid var(--border-color);
                padding: 0.6rem 0;
                margin-top: 1.2rem;
                width: 100%;
                display: flex;
            }

            .marquee-content {
                display: inline-block;
                animation: marquee 25s linear infinite;
                color: #818cf8;
                font-size: 0.85rem;
                font-weight: 600;
                letter-spacing: 0.05em;
                text-transform: uppercase;
                padding-right: 2rem;
            }

            @keyframes marquee {
                0% { transform: translate3d(0, 0, 0); }
                100% { transform: translate3d(-50%, 0, 0); }
            }

            .card {
                background: rgba(17, 24, 39, 0.5);
                backdrop-filter: blur(20px);
                -webkit-backdrop-filter: blur(20px);
                border: 1px solid var(--border-color);
                border-radius: 24px;
                padding: 2.25rem;
                box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
                display: flex;
                flex-direction: column;
                gap: 1.5rem;
                transition: transform 0.3s ease, border-color 0.3s ease;
            }

            .card:hover {
                border-color: rgba(255, 255, 255, 0.12);
            }

            .form-group {
                display: flex;
                flex-direction: column;
                gap: 0.75rem;
            }

            label {
                font-size: 0.95rem;
                font-weight: 600;
                color: #e2e8f0;
                display: flex;
                justify-content: space-between;
            }

            .char-counter {
                font-weight: 400;
                color: var(--text-secondary);
                font-size: 0.85rem;
            }

            textarea {
                width: 100%;
                min-height: 120px;
                background: rgba(10, 15, 26, 0.6);
                border: 1px solid rgba(255, 255, 255, 0.1);
                border-radius: 16px;
                padding: 1rem;
                color: var(--text-primary);
                font-family: inherit;
                font-size: 1rem;
                line-height: 1.5;
                resize: vertical;
                outline: none;
                transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            }

            textarea:focus {
                border-color: var(--accent);
                box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.15);
                background: rgba(10, 15, 26, 0.8);
            }

            .examples-container {
                display: flex;
                flex-direction: column;
                gap: 0.5rem;
            }

            .examples-title {
                font-size: 0.85rem;
                font-weight: 600;
                color: var(--text-secondary);
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }

            .examples-list {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
            }

            .example-chip {
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.06);
                color: #cbd5e1;
                border-radius: 12px;
                padding: 0.5rem 0.85rem;
                font-size: 0.85rem;
                cursor: pointer;
                transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
                max-width: 250px;
            }

            .example-chip:hover {
                background: rgba(99, 102, 241, 0.08);
                border-color: rgba(99, 102, 241, 0.3);
                color: #a5b4fc;
                transform: translateY(-1px);
            }

            button {
                background: var(--accent-gradient);
                color: white;
                border: none;
                border-radius: 16px;
                padding: 1rem 1.5rem;
                font-size: 1rem;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
                display: flex;
                justify-content: center;
                align-items: center;
                gap: 0.5rem;
                box-shadow: 0 4px 20px rgba(99, 102, 241, 0.3);
            }

            button:hover {
                transform: translateY(-2px);
                box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4);
                filter: brightness(1.1);
            }

            button:active {
                transform: translateY(0);
            }

            button:disabled {
                opacity: 0.6;
                cursor: not-allowed;
                transform: none;
                box-shadow: none;
            }

            /* Loader */
            .loader {
                width: 20px;
                height: 20px;
                border: 3px solid rgba(255, 255, 255, 0.3);
                border-radius: 50%;
                border-top-color: #white;
                animation: spin 1s ease-in-out infinite;
                display: none;
            }

            @keyframes spin {
                to { transform: rotate(360deg); }
            }

            /* Result Box */
            .result-container {
                display: none;
                flex-direction: column;
                gap: 1.25rem;
                border-radius: 20px;
                padding: 1.5rem;
                background: rgba(255, 255, 255, 0.02);
                border: 1px solid rgba(255, 255, 255, 0.05);
                animation: slideDown 0.4s cubic-bezier(0.16, 1, 0.3, 1) forwards;
            }

            @keyframes slideDown {
                from { opacity: 0; transform: translateY(-10px); }
                to { opacity: 1; transform: translateY(0); }
            }

            .result-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
            }

            .result-label {
                font-size: 0.85rem;
                font-weight: 600;
                color: var(--text-secondary);
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }

            .category-badge {
                display: inline-flex;
                align-items: center;
                gap: 0.5rem;
                padding: 0.75rem 1.25rem;
                border-radius: 16px;
                font-weight: 700;
                font-size: 1.15rem;
                box-shadow: 0 10px 25px -5px var(--glow);
                background: var(--bg);
                border: 1px solid var(--border);
                color: var(--color);
            }

            .confidence-section {
                display: flex;
                flex-direction: column;
                gap: 0.5rem;
                margin-top: 0.5rem;
            }

            .confidence-text {
                display: flex;
                justify-content: space-between;
                font-size: 0.9rem;
                color: #e2e8f0;
                font-weight: 500;
            }

            .progress-container {
                height: 8px;
                background: rgba(255, 255, 255, 0.05);
                border-radius: 9999px;
                overflow: hidden;
            }

            .progress-bar {
                height: 100%;
                border-radius: 9999px;
                width: 0;
                background: var(--accent-gradient);
                transition: width 0.8s cubic-bezier(0.34, 1.56, 0.64, 1);
            }

            /* Error alert */
            .error-container {
                display: none;
                background: rgba(239, 68, 68, 0.1);
                border: 1px solid rgba(239, 68, 68, 0.2);
                color: #fca5a5;
                padding: 1rem 1.25rem;
                border-radius: 16px;
                font-size: 0.95rem;
                align-items: center;
                gap: 0.75rem;
                animation: slideDown 0.4s cubic-bezier(0.16, 1, 0.3, 1) forwards;
            }

            footer {
                text-align: center;
                color: #475569;
                font-size: 0.85rem;
                margin-top: 1rem;
            }

            footer a {
                color: #6366f1;
                text-decoration: none;
                transition: color 0.2s;
            }

            footer a:hover {
                color: #818cf8;
            }

            /* Responsive tweaks */
            @media (max-width: 640px) {
                h1 { font-size: 2rem; }
                .card { padding: 1.5rem; }
                .category-badge { font-size: 1rem; }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <header>
                <div class="logo-badge">
                    <svg style="width:16px; height:16px;" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2.5" d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-6 9l2 2 4-4" />
                    </svg>
                    InvoiceSathi
                </div>
                <h1>InvoiceSathi</h1>
                <p class="subtitle">Effortless invoice sorting, sharper financial decisions.</p>
                <div class="marquee-container">
                    <div class="marquee-content">
                        Logistics &nbsp;•&nbsp; Office Supplies &nbsp;•&nbsp; Cloud/Software &nbsp;•&nbsp; Utilities &nbsp;•&nbsp; Travel &nbsp;•&nbsp; Inventory &nbsp;•&nbsp;
                        Logistics &nbsp;•&nbsp; Office Supplies &nbsp;•&nbsp; Cloud/Software &nbsp;•&nbsp; Utilities &nbsp;•&nbsp; Travel &nbsp;•&nbsp; Inventory &nbsp;•&nbsp;
                    </div>
                </div>
            </header>

            <div class="card">
                <div class="form-group">
                    <label for="invoice-text">
                        Invoice Description
                        <span class="char-counter" id="char-counter">0 / 500 characters</span>
                    </label>
                    <textarea id="invoice-text" maxlength="500" placeholder="e.g. Blue Dart courier charges for warehouse delivery..."></textarea>
                </div>

                <div class="examples-container">
                    <p class="examples-title">Try click examples</p>
                    <div class="examples-list">
                        <div class="example-chip" onclick="fillExample('Blue Dart courier charges for warehouse delivery')">📦 Blue Dart Logistics</div>
                        <div class="example-chip" onclick="fillExample('AWS monthly cloud hosting bill')">☁️ AWS Hosting</div>
                        <div class="example-chip" onclick="fillExample('Flight ticket to New York')">✈️ Flight to NY</div>
                        <div class="example-chip" onclick="fillExample('Office cleaning supplies')">🧹 Cleaning Supplies</div>
                        <div class="example-chip" onclick="fillExample('Electricity bill for office')">⚡ Office Electricity</div>
                        <div class="example-chip" onclick="fillExample('Purchase of raw materials for production')">🏭 Raw Materials</div>
                    </div>
                </div>

                <button id="classify-btn" onclick="classifyText()">
                    <span class="loader" id="btn-loader"></span>
                    <span id="btn-text">Classify Invoice</span>
                </button>

                <div class="error-container" id="error-box">
                    <svg style="width:20px; height:20px; flex-shrink: 0;" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
                    </svg>
                    <span id="error-message"></span>
                </div>

                <div class="result-container" id="result-box">
                    <div class="result-header">
                        <span class="result-label">Predicted Expense Category</span>
                    </div>
                    
                    <div>
                        <div class="category-badge" id="category-badge">
                            <span id="category-icon"></span>
                            <span id="category-text">Logistics</span>
                        </div>
                    </div>

                    <div class="confidence-section">
                        <div class="confidence-text">
                            <span>Confidence Score</span>
                            <span id="confidence-percentage">0%</span>
                        </div>
                        <div class="progress-container">
                            <div class="progress-bar" id="confidence-bar"></div>
                        </div>
                    </div>
                </div>
            </div>

            <footer>
                Powered by FastAPI & scikit-learn | View <a href="/docs" target="_blank">Swagger API Docs</a>
            </footer>
        </div>

        <script>
            const textarea = document.getElementById('invoice-text');
            const charCounter = document.getElementById('char-counter');
            const resultBox = document.getElementById('result-box');
            const errorBox = document.getElementById('error-box');
            const classifyBtn = document.getElementById('classify-btn');
            const btnLoader = document.getElementById('btn-loader');
            const btnText = document.getElementById('btn-text');
            const categoryBadge = document.getElementById('category-badge');
            const categoryIcon = document.getElementById('category-icon');
            const categoryText = document.getElementById('category-text');
            const confidencePercentage = document.getElementById('confidence-percentage');
            const confidenceBar = document.getElementById('confidence-bar');

            // Category Design Configuration
            const categoryConfigs = {
                "Logistics": {
                    color: "#60a5fa",
                    bg: "rgba(59, 130, 246, 0.12)",
                    border: "rgba(59, 130, 246, 0.25)",
                    glow: "rgba(59, 130, 246, 0.3)",
                    icon: `<svg style="width:22px; height:22px;" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 17a2 2 0 11-4 0 2 2 0 014 0zM19 17a2 2 0 11-4 0 2 2 0 014 0z"/><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16V6a1 1 0 00-1-1H4a1 1 0 00-1 1v10a1 1 0 001 1h1m8-1a1 1 0 01-1 1H9m4-1V8a1 1 0 011-1h2.586a1 1 0 01.707.293l2.414 2.414a1 1 0 01.293.707V15a1 1 0 01-1 1h-2"/></svg>`
                },
                "Office Supplies": {
                    color: "#34d399",
                    bg: "rgba(52, 211, 153, 0.12)",
                    border: "rgba(52, 211, 153, 0.25)",
                    glow: "rgba(52, 211, 153, 0.3)",
                    icon: `<svg style="width:22px; height:22px;" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15.232 5.232l3.536 3.536m-2.036-5.036a2.5 2.5 0 113.536 3.536L6.5 21.036H3v-3.572L16.732 3.732z"/></svg>`
                },
                "Cloud/Software": {
                    color: "#c084fc",
                    bg: "rgba(192, 132, 252, 0.12)",
                    border: "rgba(192, 132, 252, 0.25)",
                    glow: "rgba(192, 132, 252, 0.3)",
                    icon: `<svg style="width:22px; height:22px;" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M3 15a4 4 0 004 4h9a5 5 0 10-.1-9.999 5.002 5.002 0 10-9.78 2.096A4.001 4.001 0 003 15z"/></svg>`
                },
                "Utilities": {
                    color: "#fbbf24",
                    bg: "rgba(251, 191, 36, 0.12)",
                    border: "rgba(251, 191, 36, 0.25)",
                    glow: "rgba(251, 191, 36, 0.3)",
                    icon: `<svg style="width:22px; height:22px;" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"/></svg>`
                },
                "Travel": {
                    color: "#fb7185",
                    bg: "rgba(251, 113, 133, 0.12)",
                    border: "rgba(251, 113, 133, 0.25)",
                    glow: "rgba(251, 113, 133, 0.3)",
                    icon: `<svg style="width:22px; height:22px;" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 19l9 2-9-18-9 18 9-2zm0 0v-8"/></svg>`
                },
                "Inventory": {
                    color: "#fb923c",
                    bg: "rgba(251, 146, 60, 0.12)",
                    border: "rgba(251, 146, 60, 0.25)",
                    glow: "rgba(251, 146, 60, 0.3)",
                    icon: `<svg style="width:22px; height:22px;" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M20 7l-8-4-8 4m16 0l-8 4m8-4v10l-8 4m0-10L4 7m8 4v10M4 7v10l8 4"/></svg>`
                }
            };

            // Textarea input watcher
            textarea.addEventListener('input', () => {
                const len = textarea.value.length;
                charCounter.textContent = `${len} / 500 characters`;
            });

            function fillExample(text) {
                textarea.value = text;
                // trigger input event to update char counter
                textarea.dispatchEvent(new Event('input'));
                
                // Add minor glow transition when filling example
                textarea.style.transform = "scale(1.01)";
                setTimeout(() => textarea.style.transform = "scale(1)", 150);
            }

            async function classifyText() {
                const text = textarea.value.trim();
                
                // Reset states
                resultBox.style.display = 'none';
                errorBox.style.display = 'none';
                
                if (!text) {
                    showError("Please enter some invoice text to classify.");
                    return;
                }

                // Set loading state
                classifyBtn.disabled = true;
                btnLoader.style.display = 'inline-block';
                btnText.textContent = 'Processing...';

                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({ text })
                    });

                    const data = await response.json();

                    if (!response.ok) {
                        throw new Error(data.detail || 'Prediction failed');
                    }

                    // Display results
                    showResult(data.category, data.confidence);

                } catch (err) {
                    showError(err.message || 'Something went wrong. Please check if the ML model is trained.');
                } finally {
                    classifyBtn.disabled = false;
                    btnLoader.style.display = 'none';
                    btnText.textContent = 'Classify Invoice';
                }
            }

            function showError(msg) {
                document.getElementById('error-message').textContent = msg;
                errorBox.style.display = 'flex';
            }

            function showResult(category, confidence) {
                const config = categoryConfigs[category] || {
                    color: "#cbd5e1",
                    bg: "rgba(255, 255, 255, 0.05)",
                    border: "rgba(255, 255, 255, 0.1)",
                    glow: "rgba(255, 255, 255, 0.2)",
                    icon: `<svg style="width:22px; height:22px;" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8.228 9c.549-1.165 2.03-2 3.772-2 2.21 0 4 1.343 4 3 0 1.4-1.278 2.575-3.006 2.907-.542.104-.994.54-.994 1.093m0 3h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>`
                };

                // Update category styling CSS custom properties
                categoryBadge.style.setProperty('--color', config.color);
                categoryBadge.style.setProperty('--bg', config.bg);
                categoryBadge.style.setProperty('--border', config.border);
                categoryBadge.style.setProperty('--glow', config.glow);

                categoryIcon.innerHTML = config.icon;
                categoryText.textContent = category;

                // Animate progress bar & percentage
                const confPercent = Math.round(confidence * 100);
                confidencePercentage.textContent = `${confPercent}%`;
                
                resultBox.style.display = 'flex';
                
                // Let DOM render first, then update width to trigger transition
                setTimeout(() => {
                    confidenceBar.style.width = `${confPercent}%`;
                }, 50);
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.get("/health")
def health():

    return {"status": "ok", "model_loaded": MODEL is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    global MODEL
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Text field cannot be empty.")

    if MODEL is None:
        try:
            load_model()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")

    clean = preprocess_text(request.text)
    category = MODEL.predict([clean])[0]
    proba = MODEL.predict_proba([clean])[0]
    confidence = float(max(proba))

    return PredictResponse(category=category, confidence=round(confidence, 4))
