#!/usr/bin/env python3
"""
Script to find Git installation and upload to GitHub
"""

import os
import subprocess
import sys
from pathlib import Path

def find_git():
    """Find Git installation on Windows"""
    
    # Common Git installation paths on Windows
    common_paths = [
        r"C:\Program Files\Git\bin\git.exe",
        r"C:\Program Files (x86)\Git\bin\git.exe",
        r"C:\Users\{}\AppData\Local\Programs\Git\bin\git.exe".format(os.getenv('USERNAME', '')),
        r"C:\Git\bin\git.exe",
        r"C:\msysgit\bin\git.exe",
    ]
    
    # First try to find git in PATH
    try:
        result = subprocess.run(['git', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            return 'git'  # Git is in PATH
    except:
        pass
    
    # Check common installation paths
    for path in common_paths:
        if os.path.exists(path):
            return path
    
    # Try to find Git using where command
    try:
        result = subprocess.run(['where', 'git'], capture_output=True, text=True, shell=True)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip().split('\n')[0]
    except:
        pass
    
    return None

def run_git_command(git_path, command, description=""):
    """Run a git command with the found git path"""
    try:
        print(f"🔄 {description}")
        full_command = f'"{git_path}" {command}'
        result = subprocess.run(full_command, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {description} - Success")
            if result.stdout.strip():
                print(f"   Output: {result.stdout.strip()}")
            return True
        else:
            print(f"❌ {description} - Failed")
            if result.stderr.strip():
                print(f"   Error: {result.stderr.strip()}")
            return False
    except Exception as e:
        print(f"❌ {description} - Exception: {e}")
        return False

def create_gitignore():
    """Create .gitignore if it doesn't exist"""
    if os.path.exists('.gitignore'):
        print("✅ .gitignore already exists")
        return True
    
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg
MANIFEST

# Virtual environments
myenv/
venv/
env/
ENV/

# Dataset (too large for GitHub)
News _dataset/

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Logs
*.log

# Temporary files
*.tmp
*.temp
"""
    
    try:
        with open('.gitignore', 'w') as f:
            f.write(gitignore_content)
        print("✅ Created .gitignore file")
        return True
    except Exception as e:
        print(f"❌ Failed to create .gitignore: {e}")
        return False

def upload_with_git(git_path):
    """Upload project to GitHub using found Git"""
    
    print(f"🚀 UPLOADING TO GITHUB")
    print("=" * 30)
    print(f"Using Git: {git_path}")
    print()
    
    # Step 1: Create .gitignore
    print("📋 Step 1: Create .gitignore")
    print("-" * 25)
    if not create_gitignore():
        return False
    
    # Step 2: Initialize Git repository
    print(f"\n📋 Step 2: Initialize Git Repository")
    print("-" * 35)
    
    if not os.path.exists('.git'):
        if not run_git_command(git_path, 'init', "Initializing Git repository"):
            return False
    else:
        print("✅ Git repository already exists")
    
    # Step 3: Configure Git
    print(f"\n📋 Step 3: Configure Git")
    print("-" * 20)
    
    commands = [
        ('config user.name "Shivansh3636"', "Setting Git username"),
        ('config user.email "shivanshsri2003@gmail.com"', "Setting Git email"),
    ]
    
    for command, description in commands:
        if not run_git_command(git_path, command, description):
            return False
    
    # Step 4: Add remote origin
    print(f"\n📋 Step 4: Add Remote Repository")
    print("-" * 30)
    
    repo_url = "https://github.com/Shivansh3636/Fake-News-Dectecion-.git"
    
    # Check if remote already exists
    result = subprocess.run(f'"{git_path}" remote get-url origin', shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        if not run_git_command(git_path, f'remote add origin {repo_url}', "Adding remote origin"):
            return False
    else:
        print("✅ Remote origin already exists")
        # Update remote URL if different
        if not run_git_command(git_path, f'remote set-url origin {repo_url}', "Updating remote origin URL"):
            return False
    
    # Step 5: Add files to Git
    print(f"\n📋 Step 5: Add Files to Git")
    print("-" * 25)
    
    if not run_git_command(git_path, 'add .', "Adding all files to Git"):
        return False
    
    # Step 6: Check status
    print(f"\n📋 Step 6: Check Git Status")
    print("-" * 25)
    
    run_git_command(git_path, 'status --short', "Checking Git status")
    
    # Step 7: Commit changes
    print(f"\n📋 Step 7: Commit Changes")
    print("-" * 23)
    
    commit_message = "feat: Add streamlined fake news detection web server with ensemble models"
    if not run_git_command(git_path, f'commit -m "{commit_message}"', "Committing changes"):
        # Check if there are no changes to commit
        result = subprocess.run(f'"{git_path}" status --porcelain', shell=True, capture_output=True, text=True)
        if not result.stdout.strip():
            print("✅ No changes to commit (repository is up to date)")
        else:
            print("❌ Commit failed - there might be an issue")
            return False
    
    # Step 8: Push to GitHub
    print(f"\n📋 Step 8: Push to GitHub")
    print("-" * 22)
    
    # Try to push to main branch first, then master if main doesn't exist
    branches_to_try = ['main', 'master']
    
    for branch in branches_to_try:
        print(f"Trying to push to '{branch}' branch...")
        if run_git_command(git_path, f'push -u origin {branch}', f"Pushing to {branch} branch"):
            print(f"✅ Successfully pushed to {branch} branch")
            return True
        else:
            print(f"❌ Failed to push to {branch} branch")
            if branch == 'main':
                print("Trying master branch...")
                continue
    
    # If both branches fail, try force push to main
    print("Trying force push to main branch...")
    if run_git_command(git_path, 'push -u origin main --force', "Force pushing to main branch"):
        print(f"✅ Successfully force pushed to main branch")
        return True
    
    print("❌ Failed to push to any branch")
    return False

def main():
    """Main function"""
    
    print("🔍 FINDING GIT AND UPLOADING TO GITHUB")
    print("=" * 45)
    
    # Check if we're in the right directory
    if not os.path.exists('web_server.py'):
        print("❌ Error: web_server.py not found. Please run this script from the project root directory.")
        sys.exit(1)
    
    # Find Git installation
    print("🔍 Looking for Git installation...")
    git_path = find_git()
    
    if not git_path:
        print("❌ Git not found!")
        print("\n💡 Solutions:")
        print("1. Install Git from: https://git-scm.com/downloads")
        print("2. Add Git to your PATH environment variable")
        print("3. Use Option 2 (Manual upload via GitHub web interface)")
        print("\nFor manual upload:")
        print("1. Create a ZIP of this folder (exclude myenv/ and News _dataset/)")
        print("2. Go to: https://github.com/Shivansh3636/Fake-News-Dectecion-")
        print("3. Click 'Add file' → 'Upload files'")
        print("4. Upload your ZIP file")
        sys.exit(1)
    
    print(f"✅ Found Git at: {git_path}")
    
    # Test Git
    try:
        result = subprocess.run(f'"{git_path}" --version', shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ Git version: {result.stdout.strip()}")
        else:
            print("❌ Git test failed")
            sys.exit(1)
    except Exception as e:
        print(f"❌ Git test failed: {e}")
        sys.exit(1)
    
    # Upload to GitHub
    if upload_with_git(git_path):
        print(f"\n🎉 SUCCESS! Project uploaded to GitHub")
        print(f"📍 Repository URL: https://github.com/Shivansh3636/Fake-News-Dectecion-")
        print(f"🌐 You can view your project at the above URL")
        print(f"\n📋 What was uploaded:")
        print(f"  ✅ Streamlined web server code")
        print(f"  ✅ Essential model files")
        print(f"  ✅ Documentation and requirements")
        print(f"  ✅ Project reports (preserved)")
        print(f"  ✅ Preprocessing data (preserved)")
        print(f"\n🚀 Next steps:")
        print(f"  1. Visit your GitHub repository")
        print(f"  2. Add a description and topics to your repo")
        print(f"  3. Consider adding a LICENSE file")
        print(f"  4. Update README.md with deployment instructions")
    else:
        print(f"\n❌ Upload failed. Please check the errors above.")
        print(f"\n💡 Alternative: Manual upload")
        print(f"  1. Create a ZIP of this folder (exclude myenv/ and News _dataset/)")
        print(f"  2. Go to: https://github.com/Shivansh3636/Fake-News-Dectecion-")
        print(f"  3. Click 'Add file' → 'Upload files'")
        print(f"  4. Upload your ZIP file")

if __name__ == "__main__":
    main()