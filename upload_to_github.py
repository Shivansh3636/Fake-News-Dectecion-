#!/usr/bin/env python3
"""
Script to clean up project and upload to GitHub
"""

import os
import subprocess
import sys
from safe_cleanup import execute_cleanup, preview_cleanup

def run_command(command, description=""):
    """Run a command and handle errors"""
    try:
        print(f"🔄 {description}")
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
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
    """Create a .gitignore file for the project"""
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

def setup_git_config():
    """Set up Git configuration"""
    commands = [
        ('git config user.name "Shivansh3636"', "Setting Git username"),
        ('git config user.email "shivanshsri2003@gmail.com"', "Setting Git email"),
    ]
    
    for command, description in commands:
        if not run_command(command, description):
            return False
    return True

def upload_to_github():
    """Main function to clean up and upload to GitHub"""
    
    print("🚀 FAKE NEWS DETECTION - GITHUB UPLOAD")
    print("=" * 50)
    
    # Step 1: Clean up the project
    print("\n📋 Step 1: Project Cleanup")
    print("-" * 25)
    
    files_to_delete, total_size = preview_cleanup()
    
    if files_to_delete:
        print(f"\nCleaning up {len(files_to_delete)} files to save {total_size/(1024*1024):.1f} MB...")
        if not execute_cleanup(files_to_delete):
            print("❌ Cleanup failed")
            return False
    else:
        print("✅ No cleanup needed")
    
    # Step 2: Create .gitignore
    print(f"\n📋 Step 2: Create .gitignore")
    print("-" * 25)
    if not create_gitignore():
        return False
    
    # Step 3: Initialize Git repository
    print(f"\n📋 Step 3: Initialize Git Repository")
    print("-" * 35)
    
    if not os.path.exists('.git'):
        if not run_command('git init', "Initializing Git repository"):
            return False
    else:
        print("✅ Git repository already exists")
    
    # Step 4: Set up Git configuration
    print(f"\n📋 Step 4: Configure Git")
    print("-" * 20)
    if not setup_git_config():
        return False
    
    # Step 5: Add remote origin
    print(f"\n📋 Step 5: Add Remote Repository")
    print("-" * 30)
    
    repo_url = "https://github.com/Shivansh3636/Fake-News-Dectecion-.git"
    
    # Check if remote already exists
    result = subprocess.run('git remote get-url origin', shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        if not run_command(f'git remote add origin {repo_url}', "Adding remote origin"):
            return False
    else:
        print("✅ Remote origin already exists")
        # Update remote URL if different
        if not run_command(f'git remote set-url origin {repo_url}', "Updating remote origin URL"):
            return False
    
    # Step 6: Add files to Git
    print(f"\n📋 Step 6: Add Files to Git")
    print("-" * 25)
    
    if not run_command('git add .', "Adding all files to Git"):
        return False
    
    # Step 7: Commit changes
    print(f"\n📋 Step 7: Commit Changes")
    print("-" * 23)
    
    commit_message = "feat: Add streamlined fake news detection web server with ensemble models"
    if not run_command(f'git commit -m "{commit_message}"', "Committing changes"):
        # Check if there are no changes to commit
        result = subprocess.run('git status --porcelain', shell=True, capture_output=True, text=True)
        if not result.stdout.strip():
            print("✅ No changes to commit (repository is up to date)")
        else:
            return False
    
    # Step 8: Push to GitHub
    print(f"\n📋 Step 8: Push to GitHub")
    print("-" * 22)
    
    # Try to push to main branch first, then master if main doesn't exist
    branches_to_try = ['main', 'master']
    
    for branch in branches_to_try:
        print(f"Trying to push to '{branch}' branch...")
        if run_command(f'git push -u origin {branch}', f"Pushing to {branch} branch"):
            print(f"✅ Successfully pushed to {branch} branch")
            break
        else:
            print(f"❌ Failed to push to {branch} branch")
            if branch == branches_to_try[-1]:  # Last branch attempt
                print("❌ Failed to push to any branch")
                return False
    
    return True

def main():
    """Main function"""
    
    # Check if we're in the right directory
    if not os.path.exists('web_server.py'):
        print("❌ Error: web_server.py not found. Please run this script from the project root directory.")
        sys.exit(1)
    
    # Check if Git is installed
    result = subprocess.run('git --version', shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print("❌ Error: Git is not installed or not in PATH.")
        print("Please install Git from https://git-scm.com/downloads")
        sys.exit(1)
    
    print(f"✅ Git version: {result.stdout.strip()}")
    
    # Run the upload process
    if upload_to_github():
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
        print(f"\n💡 Common solutions:")
        print(f"  1. Make sure you have internet connection")
        print(f"  2. Check if the repository URL is correct")
        print(f"  3. Ensure you have push access to the repository")
        print(f"  4. Try running: git push origin main --force (if needed)")

if __name__ == "__main__":
    main()