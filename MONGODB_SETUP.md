# MongoDB Integration Setup Guide

## Overview
Your Medical Image Analysis project now includes MongoDB integration to store:
- Patient information
- Medical analysis results
- Reports
- Audit logs
- User data

## Quick Start Options

### Option 1: Local MongoDB (Recommended for Development)

#### Step 1: Install MongoDB Community Server

**Windows:**
1. Download MongoDB Community Server from: https://www.mongodb.com/try/download/community
2. Run the installer (`mongodb-windows-x86_64-X.X.X.msi`)
3. Choose "Complete" installation
4. Install as a Windows Service (recommended)
5. Use default settings (Port: 27017)

**Alternative - MongoDB Compass (GUI Tool):**
- Download MongoDB Compass: https://www.mongodb.com/try/download/compass
- Includes MongoDB server and GUI interface

#### Step 2: Verify Installation

Open PowerShell and run:
```powershell
# Check if MongoDB is running
Get-Service MongoDB

# Or connect using mongo shell
mongo
```

#### Step 3: Run Your Application

The application will automatically connect to local MongoDB at `localhost:27017`

```powershell
# Activate your virtual environment (if not already active)
.\.venv\Scripts\Activate.ps1

# Run the Streamlit app
python -m streamlit run app/streamlit_app.py
```

The app will show "🗄️ Database Connected" in the sidebar if successful!

---

### Option 2: MongoDB Atlas (Cloud - Free Tier Available)

#### Step 1: Create MongoDB Atlas Account

1. Go to: https://www.mongodb.com/cloud/atlas/register
2. Sign up for free account
3. Create a new cluster (M0 Free tier is perfect for development)

#### Step 2: Get Connection String

1. In Atlas, click "Connect" on your cluster
2. Choose "Connect your application"
3. Copy the connection string (looks like: `mongodb+srv://username:password@cluster.mongodb.net/`)

#### Step 3: Configure Your Application

Edit `config.py`:

```python
MONGODB_CONFIG = {
    # ... existing config ...
    
    # Add your Atlas connection string
    "atlas_uri": "mongodb+srv://your-username:your-password@cluster.mongodb.net/medvision_ai?retryWrites=true&w=majority",
    
    # Enable Atlas
    "use_atlas": True,  # Change to True
}
```

Or use environment variable (better for security):

```powershell
# Set environment variable
$env:MONGODB_ATLAS_URI = "mongodb+srv://username:password@cluster.mongodb.net/"
```

---

### Option 3: Run Without MongoDB

The application works perfectly fine without MongoDB! If MongoDB is not available:
- The app will show "⚠️ Database Offline" in sidebar
- All analysis features work normally
- Data is not persisted to database
- Session statistics still work

---

## Database Structure

### Collections Created:

1. **patients** - Patient demographic information
   ```json
   {
     "patient_id": "PAT20240107150000",
     "name": "John Doe",
     "age": 45,
     "gender": "Male",
     "medical_history": "...",
     "created_at": "2024-01-07T15:00:00"
   }
   ```

2. **medical_analyses** - AI analysis results
   ```json
   {
     "analysis_id": "ANA20240107150000abc123",
     "patient_id": "PAT20240107150000",
     "modality": "Chest X-Ray",
     "prediction": "Normal",
     "confidence": 0.92,
     "diagnosis": "No significant abnormalities detected",
     "timestamp": "2024-01-07T15:00:00"
   }
   ```

3. **medical_reports** - Generated reports
4. **audit_logs** - System activity logs
5. **users** - User management (for future features)

---

## Features Enabled with MongoDB

✅ **Patient Record Management**
- Store and retrieve patient information
- Track medical history

✅ **Analysis History**
- View all past analyses
- Search by patient, date, or modality

✅ **Statistics Dashboard**
- Total analyses performed
- Analysis breakdown by modality
- Patient demographics

✅ **Audit Logging**
- Track all system actions
- Compliance and security

✅ **Data Export**
- Export patient data
- Generate comprehensive reports

---

## Testing Database Connection

Run the database test script:

```powershell
# Test MongoDB connection
python src/database.py
```

Expected output:
```
✅ Connected to MongoDB database: medvision_ai
✅ Database indexes created successfully
✅ Database connection successful!
📊 Statistics: {'total_patients': 0, 'total_analyses': 0, ...}
```

---

## Troubleshooting

### "Database Offline" Warning

**Cause:** MongoDB is not running or not installed

**Solutions:**
1. Install MongoDB (see Option 1 above)
2. Start MongoDB service:
   ```powershell
   Start-Service MongoDB
   ```
3. Use MongoDB Atlas (Option 2)
4. Continue without database (Option 3)

### Connection Timeout

**Cause:** MongoDB service not started or firewall blocking

**Solutions:**
1. Check MongoDB service status:
   ```powershell
   Get-Service MongoDB
   ```
2. Start the service if stopped:
   ```powershell
   Start-Service MongoDB
   ```
3. Check firewall settings (allow port 27017)

### Authentication Failed (Atlas)

**Cause:** Incorrect username/password in connection string

**Solutions:**
1. Reset password in MongoDB Atlas
2. Update connection string in `config.py`
3. Ensure special characters in password are URL-encoded

---

## Configuration Options

Edit `config.py` to customize MongoDB settings:

```python
MONGODB_CONFIG = {
    # Local MongoDB
    "host": "localhost",
    "port": 27017,
    "database": "medvision_ai",  # Change database name
    
    # MongoDB Atlas (Cloud)
    "atlas_uri": os.getenv("MONGODB_ATLAS_URI", "mongodb://localhost:27017/"),
    "use_atlas": False,  # Set to True for cloud
    
    # Collections (customize names)
    "collections": {
        "patients": "patients",
        "analyses": "medical_analyses",
        "images": "medical_images",
        "reports": "medical_reports",
        "users": "users",
        "audit_logs": "audit_logs"
    },
    
    # Connection tuning
    "connection_timeout": 5000,
    "server_selection_timeout": 5000,
    "max_pool_size": 50,
}
```

---

## Security Best Practices

### For Production Deployment:

1. **Use Environment Variables**
   ```powershell
   $env:MONGODB_ATLAS_URI = "mongodb+srv://..."
   ```

2. **Enable Authentication**
   ```python
   # In connection string
   "mongodb://username:password@localhost:27017/"
   ```

3. **Use SSL/TLS**
   ```python
   MongoClient(uri, tls=True, tlsCAFile='path/to/ca.pem')
   ```

4. **Restrict IP Addresses**
   - In MongoDB Atlas: Network Access → Add IP Address
   - In local MongoDB: Configure `bindIp` in `mongod.conf`

5. **Regular Backups**
   ```powershell
   # Backup database
   mongodump --db medvision_ai --out ./backup
   
   # Restore database
   mongorestore --db medvision_ai ./backup/medvision_ai
   ```

---

## Using the Database Features in Streamlit App

### 1. Patient Information
When analyzing an image, expand "👤 Patient Information" to enter:
- Patient ID
- Name
- Age, Gender
- Medical History

### 2. Viewing Records
After analysis, scroll to "🗄️ Database Records" section:
- **Recent Analyses** - Last 10 analyses
- **Statistics** - Overview of all data
- **Patients** - Patient list

### 3. Automatic Saving
Every analysis is automatically saved to MongoDB (if connected) including:
- Patient details
- Image analysis results
- Confidence scores
- Timestamps

---

## Additional Resources

- MongoDB Documentation: https://docs.mongodb.com/
- MongoDB Atlas: https://www.mongodb.com/cloud/atlas
- PyMongo Documentation: https://pymongo.readthedocs.io/
- MongoDB Compass (GUI): https://www.mongodb.com/products/compass

---

## Support

If you encounter issues:
1. Check MongoDB service status
2. Verify connection string in `config.py`
3. Review application logs
4. Test connection using `python src/database.py`

The application is designed to work with or without MongoDB, so you can always run it in offline mode while troubleshooting database issues.

---

**Happy Analyzing! 🏥🔬**
