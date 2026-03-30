# Quick MongoDB Setup Script for Windows
# This script helps you set up MongoDB for the Medical Image Analysis project

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "MongoDB Setup Helper" -ForegroundColor Cyan
Write-Host "Medical Image Analysis Project" -ForegroundColor Cyan
Write-Host "========================================`n" -ForegroundColor Cyan

# Check if MongoDB is already installed
Write-Host "Checking for existing MongoDB installation..." -ForegroundColor Yellow

$mongoService = Get-Service -Name "MongoDB" -ErrorAction SilentlyContinue

if ($mongoService) {
    Write-Host "✅ MongoDB service found!" -ForegroundColor Green
    Write-Host "Service Status: $($mongoService.Status)`n" -ForegroundColor Green
    
    if ($mongoService.Status -eq "Running") {
        Write-Host "✅ MongoDB is already running!`n" -ForegroundColor Green
    } else {
        Write-Host "⚠️  MongoDB service exists but is not running." -ForegroundColor Yellow
        Write-Host "Attempting to start MongoDB...`n" -ForegroundColor Yellow
        
        try {
            Start-Service MongoDB
            Write-Host "✅ MongoDB started successfully!`n" -ForegroundColor Green
        } catch {
            Write-Host "❌ Failed to start MongoDB. You may need administrator privileges." -ForegroundColor Red
            Write-Host "Try running: Start-Service MongoDB as administrator`n" -ForegroundColor Yellow
        }
    }
    
    # Test connection
    Write-Host "Testing database connection..." -ForegroundColor Yellow
    $testResult = & python src/database.py 2>&1
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Database connection successful!`n" -ForegroundColor Green
        Write-Host "🎉 Your app is ready to use MongoDB!`n" -ForegroundColor Green
        Write-Host "Run the app with: python -m streamlit run app/streamlit_app.py" -ForegroundColor Cyan
    } else {
        Write-Host "⚠️  Could not connect to database." -ForegroundColor Yellow
        Write-Host "MongoDB may need configuration.`n" -ForegroundColor Yellow
    }
    
} else {
    Write-Host "❌ MongoDB is not installed on this system.`n" -ForegroundColor Red
    
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "Installation Options:" -ForegroundColor Cyan
    Write-Host "========================================`n" -ForegroundColor Cyan
    
    Write-Host "Option 1: Install MongoDB Community Server (Recommended)" -ForegroundColor Yellow
    Write-Host "  1. Download from: https://www.mongodb.com/try/download/community"
    Write-Host "  2. Run the installer (mongodb-windows-x86_64-X.X.X.msi)"
    Write-Host "  3. Choose 'Complete' installation"
    Write-Host "  4. Install as a Windows Service"
    Write-Host "  5. Use default port: 27017"
    Write-Host ""
    
    Write-Host "Option 2: Install via Chocolatey (if you have it)" -ForegroundColor Yellow
    Write-Host "  Run: choco install mongodb"
    Write-Host ""
    
    Write-Host "Option 3: Use MongoDB Atlas (Cloud - Free Tier)" -ForegroundColor Yellow
    Write-Host "  1. Sign up at: https://www.mongodb.com/cloud/atlas/register"
    Write-Host "  2. Create a free M0 cluster"
    Write-Host "  3. Get your connection string"
    Write-Host "  4. Update config.py with your Atlas URI"
    Write-Host ""
    
    Write-Host "Option 4: Run Without Database" -ForegroundColor Yellow
    Write-Host "  The app works perfectly without MongoDB!"
    Write-Host "  Just run: python -m streamlit run app/streamlit_app.py"
    Write-Host "  Data won't be persisted, but all analysis features work."
    Write-Host ""
    
    Write-Host "========================================`n" -ForegroundColor Cyan
    
    # Offer to open download page
    $response = Read-Host "Would you like to open the MongoDB download page now? (y/n)"
    
    if ($response -eq 'y' -or $response -eq 'Y') {
        Start-Process "https://www.mongodb.com/try/download/community"
        Write-Host "`n✅ Opening MongoDB download page in your browser..." -ForegroundColor Green
        Write-Host "After installation, run this script again to verify.`n" -ForegroundColor Cyan
    } else {
        Write-Host "`nℹ️  You can still run the app without MongoDB." -ForegroundColor Cyan
        Write-Host "Run: python -m streamlit run app/streamlit_app.py`n" -ForegroundColor Yellow
    }
}

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Additional Resources:" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "📖 Setup Guide: MONGODB_SETUP.md"
Write-Host "📝 Integration Summary: MONGODB_INTEGRATION_SUMMARY.md"
Write-Host "🧪 Test Connection: python src/database.py"
Write-Host "🚀 Run App: python -m streamlit run app/streamlit_app.py"
Write-Host "========================================`n" -ForegroundColor Cyan
