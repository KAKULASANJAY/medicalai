# MedVision AI - Quick Start Guide
## Get Started in 5 Minutes

---

## 🚀 Installation (3 Steps)

### Step 1: Setup Environment
```powershell
# Navigate to project folder
cd "C:\Users\YourName\Desktop\project M"

# Create virtual environment
python -m venv .venv

# Activate it
.venv\Scripts\Activate.ps1
```

### Step 2: Install Dependencies
```powershell
# Install all packages (takes 5-10 minutes)
pip install -r requirements.txt
```

### Step 3: Run Application
```powershell
# Start the web application
streamlit run app/streamlit_app.py
```

**That's it!** The app opens at `http://localhost:8501`

---

## 📸 Using the Application

### Analyze an Image (4 Steps)

1. **Upload Image**
   - Click "Browse files"
   - Select medical image (X-Ray, CT, MRI, etc.)

2. **Select Image Type**
   - Choose modality from dropdown
   - Enter patient details

3. **Analyze**
   - Click "Analyze Image" button
   - Wait 5-10 seconds

4. **View Results**
   - See diagnosis and confidence
   - Download PDF report
   - View heatmap visualization

---

## 🔧 Common Commands

### Start Application
```powershell
streamlit run app/streamlit_app.py
```

### Stop Application
Press `Ctrl + C` in terminal

### Restart
Close terminal and run start command again

---

## 📊 What You Can Do

✅ Analyze medical images (X-Ray, CT, MRI)  
✅ Generate professional PDF reports  
✅ View patient history  
✅ Track statistics  
✅ Export data  

---

## ❓ Troubleshooting

**Problem**: "streamlit not found"  
**Solution**: `pip install streamlit`

**Problem**: Module errors  
**Solution**: `pip install -r requirements.txt`

**Problem**: Port already in use  
**Solution**: `streamlit run app/streamlit_app.py --server.port 8502`

---

## 📞 Need Help?

- Full Documentation: See `CLIENT_DOCUMENTATION.md`
- Technical Details: See `README.md`
- Deployment: See `DEPLOYMENT.md`

---

**MedVision AI** - Medical Image Analysis Made Simple
