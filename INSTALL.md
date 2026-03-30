# MedVision AI - Installation Guide

## Quick Start (5 Minutes)

### Step 1: Install Python
Download and install Python 3.10 or higher from [python.org](https://www.python.org/downloads/)

**Important:** During installation, check ✅ "Add Python to PATH"

### Step 2: Open Terminal
- **Windows:** Press `Win + R`, type `cmd`, press Enter
- **Mac/Linux:** Open Terminal app

### Step 3: Navigate to Project Folder
```bash
cd path/to/MedVision_AI_Project
```

### Step 4: Create Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Mac/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### Step 5: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 6: Run the Application
```bash
streamlit run app/streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`

---

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM | 4 GB | 8 GB+ |
| Storage | 500 MB | 1 GB |
| Python | 3.10 | 3.11+ |
| OS | Windows 10/macOS 10.15/Ubuntu 20.04 | Latest |

---

## Troubleshooting

### "pip not found"
```bash
python -m pip install --upgrade pip
```

### "Module not found"
```bash
pip install -r requirements.txt --force-reinstall
```

### Port 8501 in use
```bash
streamlit run app/streamlit_app.py --server.port 8502
```

### Permission denied (Mac/Linux)
```bash
chmod +x .venv/bin/activate
```

---

## Features

- 🔬 **Multi-Modality Support:** X-Ray, CT Scan, MRI, Ultrasound, Retinal Scans
- 🤖 **AI-Powered Analysis:** Advanced deep learning algorithms
- 📊 **Detailed Reports:** Downloadable diagnosis reports
- 🛡️ **Medical Image Validation:** Rejects non-medical images
- 📈 **Statistics Dashboard:** Track analysis history

---

## Support

For issues or questions, contact the development team.

© 2026 MedVision AI - Medical Image Analysis System
