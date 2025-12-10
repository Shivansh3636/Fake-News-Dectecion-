@echo off
echo ================================================================
echo        FAKE NEWS DETECTION - PREPARE FOR GITHUB UPLOAD
echo ================================================================
echo.

:: Set color
color 0B

:: Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python is not installed
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

echo ✓ Python found
echo.

:: Run cleanup
echo Running project cleanup...
echo This will remove non-essential files while preserving:
echo   - Documents (.docx, .pdf files)
echo   - Preprocessing data
echo   - Essential web server files
echo.

python safe_cleanup.py

echo.
echo ================================================================
echo                    NEXT STEPS FOR GITHUB UPLOAD
echo ================================================================
echo.
echo Option 1 - Install Git and use automated script:
echo   1. Download Git from: https://git-scm.com/downloads
echo   2. Install Git with default settings
echo   3. Restart this command prompt
echo   4. Run: python upload_to_github.py
echo.
echo Option 2 - Manual upload via GitHub web interface:
echo   1. Create a ZIP file of this folder (exclude myenv and News _dataset)
echo   2. Go to: https://github.com/Shivansh3636/Fake-News-Dectecion-
echo   3. Click "Add file" → "Upload files"
echo   4. Upload your ZIP file
echo.
echo Option 3 - Read the detailed guide:
echo   Open: GITHUB_UPLOAD_GUIDE.md
echo.
echo Repository URL: https://github.com/Shivansh3636/Fake-News-Dectecion-
echo Username: Shivansh3636
echo Email: shivanshsri2003@gmail.com
echo.
pause