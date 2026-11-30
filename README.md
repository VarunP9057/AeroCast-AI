# AeroCast AI: AI-Powered Airport Traffic Analytics & Forecasting System

[![Python](https://img.shields.io/badge/Python-3.11-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB.svg?style=flat&logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-8.3-646CFF.svg?style=flat&logo=vite&logoColor=white)](https://vitejs.dev/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-FF6F00.svg?style=flat&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E.svg?style=flat&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![TailwindCSS](https://img.shields.io/badge/TailwindCSS-4.0-38B2AC.svg?style=flat&logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)

An enterprise-grade, end-to-end artificial intelligence platform engineered for multi-dimensional airport traffic analytics, passenger volume forecasting, aircraft movement projections, cargo logistics demand modeling, and real-time airspace surveillance. Built upon 27+ years of official empirical air traffic statistics from **San Francisco International Airport (SFO)** (1999–2026).

---

## 📑 Capstone Project Report
A full 20-page academic project report is published with this repository:
- **Download PDF:** [`reports/AEROCAST_AI_CAPSTONE_PROJECT_REPORT.pdf`](reports/AEROCAST_AI_CAPSTONE_PROJECT_REPORT.pdf)
- **Direct Web Link:** [`http://localhost:5173/AEROCAST_AI_CAPSTONE_PROJECT_REPORT.pdf`](http://localhost:5173/AEROCAST_AI_CAPSTONE_PROJECT_REPORT.pdf)
- **Backend API Route:** `GET /download-report`

---

## 🌟 Key Features

1. **Multi-Model Forecasting Engine:**
   - **Monthly Passenger Traffic (ANN):** Deep Multi-Layer Perceptron (Dense 64 → Dropout 0.1 → Dense 32 → Dense 1) achieving **$R^2 = 0.8767$**, **$\text{MAE} = 228,125$**, and **$\text{MAPE} = 5.99\%$**.
   - **Commercial Aircraft Landings (ANN):** Accurate seasonal flight frequency forecasting with **$R^2 = 0.7948$** and **$\text{MAPE} = 4.82\%$**.
   - **Air Cargo & Mail Demand (Random Forest):** 100-tree ensemble predicting air freight tonnage with **$R^2 = 0.6139$**.
   - **Facility-Specific Terminal Distribution:** Specialized models for Terminal 1 ($R^2 > 0.82$), Terminal 2 ($R^2 = 0.74$), Terminal 3 ($R^2 > 0.80$), and International Terminal ($R^2 = 0.79$).
   - **Operational Pressure Index (OPI):** Composite workload score (0–100 scale) synthesizing passenger surges, runway movements, and cargo density (**$R^2 = 0.7646$**, **$\text{MAE} = 4.14$**).

2. **Real-Time Airspace Radar Surveillance:**
   - Live integration with public ADS-B transponder feeds within 25 NM radius around SFO (`KSFO` $37.6213^\circ\text{N}, -122.3790^\circ\text{W}$).
   - Interactive Leaflet radar map rendering active flights, magnetic heading rotations, altitudes, ground speeds, and taxi states.
   - Spatial 3D Digital Twin visualization of aerodrome physical facilities.

3. **Leakage-Free Feature Engineering:**
   - Strict chronological train-test split (80% training: 1999–2021; 20% held-out test: 2021–2026).
   - Cyclical harmonic seasonal encodings ($\text{Month\_Sin} = \sin(2\pi m / 12)$, $\text{Month\_Cos} = \cos(2\pi m / 12)$).
   - Multi-step autoregressive lags ($\text{Lag}_1, \text{Lag}_2, \text{Lag}_3, \text{Lag}_6, \text{Lag}_{12}$) and shifted rolling momentum windows.

4. **Production Web Application:**
   - Asynchronous FastAPI backend with OpenAPI schema generation and sub-5ms inference latency.
   - Vite + React 19 single-page application with dark/light appearance modes, interactive telemetry KPI cards, and Recharts visualization.

---

## 📊 Model Benchmark Summary

Evaluated on 63 held-out test months (June 2021 to August 2026):

### 1. Passenger Forecasting Benchmark
| Rank | Model Architecture | MAE | RMSE | $R^2$ Score | MAPE (%) | WAPE (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **Original ANN (Dense 64-32)** | **228,125.32** | **281,524.25** | **0.8767** | **5.99%** | **5.64%** |
| **2** | Linear Regression (OLS) | 245,545.26 | 319,025.95 | 0.8417 | 6.67% | 6.07% |
| **3** | Experimental ANN | 281,649.09 | 343,037.34 | 0.8170 | 7.71% | 6.97% |
| **4** | Random Forest (100 Trees) | 553,258.15 | 721,947.10 | 0.1893 | 15.25% | 13.69% |

### 2. Operational Pressure Index (0–100 Scale)
| Rank | Model Architecture | MAE | RMSE | $R^2$ Score |
| :---: | :--- | :---: | :---: | :---: |
| **1** | **Operational Pressure ANN** | **4.1441** | **5.5141** | **0.7646** |
| **2** | Linear Regression | 6.1988 | 7.4136 | 0.5744 |
| **3** | Extra Trees Regressor | 7.3623 | 8.6465 | 0.4211 |
| **4** | Seasonal Naive (Lag 12) | 10.0879 | 14.0634 | -0.5314 |

---

## 🛠️ System Architecture

```
[ DataSF SFO Records (1999–2026) ]
                 │
                 ▼
[ Preprocessing & Temporal Feature Pipeline ]
   ├─ Harmonic Cyclical Encodings (Month_Sin / Month_Cos)
   ├─ Multi-Step Autoregressive Lags (1, 2, 3, 6, 12)
   └─ Shifted Rolling Windows (3-mo, 6-mo)
                 │
                 ▼
[ Task-Specialized ML / ANN Inference Core ]
   ├─ Passenger ANN (Dense 64-32, Adam, EarlyStopping)
   ├─ Aircraft Landings ANN
   ├─ Cargo Random Forest Regressor
   ├─ Terminal Ensembles (T1, T2, T3, Intl)
   └─ Operational Pressure Index ANN
                 │
                 ▼
[ FastAPI Asynchronous Backend Service (Port 8000) ]
   ├─ REST Endpoints (/api/forecast, /api/analytics, /download-report)
   └─ Real-Time ADS-B Live Radar Proxy (/api/airport/live)
                 │
                 ▼
[ Vite + React 19 Frontend Dashboard (Port 5173) ]
   ├─ Overview KPI Cards & Alert Center
   ├─ Passenger, Aircraft & Cargo Analytics (Recharts)
   ├─ Interactive ANN Forecasting Playground
   └─ SFO Live Radar Surveillance Map (Leaflet)
```

---

## 🚀 Quick Start Guide

### Prerequisites
- Python 3.10+
- Node.js 18+ & npm

### 1. Clone the Repository
```bash
git clone https://github.com/VarunP9057/AeroCast-AI.git
cd AeroCast-AI
```

### 2. Backend Setup
```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install Python dependencies
pip install -r requirements.txt

# Start FastAPI backend
OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Backend API will be running at: `http://127.0.0.1:8000/`  
Interactive Swagger Docs: `http://127.0.0.1:8000/docs`

### 3. Frontend Setup
In a new terminal window:
```bash
cd frontend
npm install
npm run dev
```
Open your browser at: `http://localhost:5173/`

---

## 📡 API Reference Summary

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `GET /` | GET | Root API service status and project metadata |
| `GET /health` | GET | Health probe reporting service state |
| `POST /api/forecast` | POST | Generate next-month passenger forecast from lag inputs |
| `GET /api/analytics/passengers/detailed` | GET | Historical monthly passenger traffic & peak records |
| `GET /api/analytics/aircraft/monthly` | GET | Historical landing counts and landed weight totals |
| `GET /api/analytics/cargo/monthly` | GET | Historical freight and express mail volume trends |
| `POST /api/terminal-forecast` | POST | Facility-specific passenger projections (T1, T2, T3, Intl) |
| `POST /api/operational-pressure` | POST | Composite 0–100 airport workload stress forecast |
| `GET /api/airport/live` | GET | Real-time ADS-B aircraft positions within 25 NM of SFO |
| `GET /download-report` | GET | Direct download of the full 20-page capstone report PDF |

---

## 📂 Repository Structure

```
AeroCast-AI/
├── backend/                  # FastAPI service
│   ├── main.py               # Main application router & middleware
│   ├── routes/               # Modular route handlers (analytics, forecast, live radar)
│   ├── schemas/              # Pydantic input/output validation schemas
│   └── services/             # Model loading, scaling & inference logic
├── frontend/                 # Vite + React 19 Single Page Application
│   ├── src/
│   │   ├── components/       # Topbar, Sidebar, Navigation components
│   │   ├── pages/            # Overview, Analytics, ANN Forecasting, Live Radar
│   │   └── services/         # Axios API client
│   └── public/               # Static assets & downloadable report PDF
├── models/                   # Serialized model artifacts (.keras, .pkl, metadata)
│   ├── ann/                  # Primary Passenger ANN model & scalers
│   ├── aircraft_forecasting/ # Landings forecasting models
│   ├── cargo_forecasting/    # Freight models
│   ├── operational_pressure/ # OPI ANN & baseline models
│   └── terminal_forecasting/ # Facility-specific models (T1, T2, T3, Intl)
├── data/                     # Engineered feature tables & processed datasets
├── datasets/                 # Historical raw SFO air traffic CSV files
├── reports/                  # Generated figures, evaluation CSVs & Capstone Report PDF
│   ├── AEROCAST_AI_CAPSTONE_PROJECT_REPORT.pdf  # Full 20-page report
│   ├── build_capstone_report.py                # ReportLab PDF compiler script
│   └── pdf_figures/                            # High-resolution matplotlib charts
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 🎓 Academic Information
- **Project:** AeroCast AI (Capstone Project)
- **Degree:** MSc Artificial Intelligence & Machine Learning
- **Institution:** Christ University, Bengaluru, India
- **Author:** Varun Pawar (`2648549`)
- **Course:** Advanced Machine Learning

---

## 📄 License
This project is released under the [MIT License](LICENSE).
