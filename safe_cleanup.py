#!/usr/bin/env python3
"""
Safe cleanup script - removes only obviously non-essential files
"""

import os
import shutil

def preview_cleanup():
    """Show what files will be deleted without actually deleting them"""
    
    # Files that are definitely not needed for web server
    # EXCLUDING documents and preprocessing files as requested
    files_to_remove = [
        # Test files
        'test_article.html',
        'TEST_URL_LOCALLY.txt',
        'URL_ANALYSIS_QUICKSTART.txt',
        'URL_TESTING_GUIDE.md',
        
        # Training logs and temporary files
        'training.log',
        
        # GPU test files
        'test_gpu_optimized.py',
        'test_gpu_setup.py',
        'test_model.py',
        
        # Model visualization
        'models/ensemble_results.png',
        
        # Training scripts that are not needed for web server
        'train_model.py',
        'optimized_train_model.py',
        'optimized_training_script.py',
        'distilbert_30_epochs.py',
        'lightweight_models.py',
        'validate_model.py',
        
        # Additional training files not used by web server
        'fast_training.py',           # Training script, not needed for web server
        'preprocess_data.py',         # Data preprocessing, not needed for web server
        'install_fast_dependencies.py', # Installation helper, not needed for web server
        
        # Cleanup scripts (keep one for future use)
        'cleanup_project.py',         # More complex cleanup script
        
        # Enhancement summary (keeping other docs)
        'ENHANCEMENT_SUMMARY.md',
        
        # Batch files (not essential for web server)
        'setup.bat',
        'run_fake_news_detection.bat',
    ]
    
    print("🔍 CLEANUP PREVIEW - Files to be deleted:")
    print("=" * 50)
    
    found_files = []
    total_size = 0
    
    print("\n📁 FILES THAT WILL BE DELETED:")
    print("-" * 35)
    
    for file_path in files_to_remove:
        if os.path.exists(file_path):
            try:
                if os.path.isfile(file_path):
                    size = os.path.getsize(file_path)
                    print(f"  📄 {file_path} ({size/1024:.1f} KB)")
                    found_files.append(file_path)
                    total_size += size
                elif os.path.isdir(file_path):
                    size = sum(os.path.getsize(os.path.join(root, f)) 
                              for root, dirs, files in os.walk(file_path) 
                              for f in files)
                    print(f"  📁 {file_path}/ ({size/1024:.1f} KB)")
                    found_files.append(file_path)
                    total_size += size
            except Exception as e:
                print(f"  ⚠️ {file_path} (Error reading size: {e})")
                found_files.append(file_path)
    
    print(f"\n📊 CLEANUP SUMMARY:")
    print(f"Files to delete: {len(found_files)}")
    print(f"Space to save: {total_size/(1024*1024):.1f} MB")
    
    print(f"\n✅ FILES THAT WILL BE PRESERVED:")
    print("-" * 35)
    preserved_files = [
        # Documents (preserved as requested)
        'FP-3_final1 (1).docx',
        'FP-3_final1 (1).pdf', 
        'PBL 3 report writing.docx',
        'REPORT WRITING PBL-2 document.docx',
        
        # Preprocessing files (preserved as requested)
        'processed_data/preprocessing_stats.pkl',
        'processed_data/X_test.pkl',
        'processed_data/X_train.pkl', 
        'processed_data/X_val.pkl',
        'processed_data/y_test.pkl',
        'processed_data/y_train.pkl',
        'processed_data/y_val.pkl',
        
        # Essential files for web server (ONLY these are needed)
        'web_server.py',              # Main web server
        'model_architecture.py',      # Model class definitions (imported by web_server.py)
        'fast_ml_ensemble.py',        # Feature extractor class (imported by web_server.py)
        'requirements.txt',           # Dependencies
        'constraints.txt',            # Version constraints
        'README.md',                  # Documentation
        'verify_installation.py',     # Installation verification
        'safe_cleanup.py',            # This cleanup script
    ]
    
    for file_path in preserved_files:
        if os.path.exists(file_path):
            print(f"  ✓ {file_path}")
    
    return found_files, total_size

def execute_cleanup(files_to_remove):
    """Actually delete the files"""
    
    print(f"\n🧹 EXECUTING CLEANUP...")
    print("=" * 30)
    
    removed_count = 0
    total_size_removed = 0
    
    for file_path in files_to_remove:
        if os.path.exists(file_path):
            try:
                if os.path.isfile(file_path):
                    size = os.path.getsize(file_path)
                    os.remove(file_path)
                    print(f"✓ Removed: {file_path}")
                    total_size_removed += size
                    removed_count += 1
                elif os.path.isdir(file_path):
                    size = sum(os.path.getsize(os.path.join(root, f)) 
                              for root, dirs, files in os.walk(file_path) 
                              for f in files)
                    shutil.rmtree(file_path)
                    print(f"✓ Removed directory: {file_path}")
                    total_size_removed += size
                    removed_count += 1
            except Exception as e:
                print(f"✗ Error removing {file_path}: {e}")
    
    print(f"\n📊 Final Summary:")
    print(f"Files removed: {removed_count}")
    print(f"Space saved: {total_size_removed/(1024*1024):.1f} MB")
    
    return removed_count > 0

if __name__ == "__main__":
    import sys
    
    # Show preview first
    files_to_delete, total_size = preview_cleanup()
    
    if not files_to_delete:
        print(f"\n⚠️ No files found to remove.")
        sys.exit(0)
    
    # Ask for confirmation
    print(f"\n❓ Do you want to proceed with deleting these {len(files_to_delete)} files?")
    print(f"   This will save {total_size/(1024*1024):.1f} MB of space.")
    print(f"   Documents and preprocessing files will be preserved.")
    
    response = input("\nType 'yes' to proceed or 'no' to cancel: ").lower().strip()
    
    if response in ['yes', 'y']:
        if execute_cleanup(files_to_delete):
            print(f"\n✅ Cleanup completed successfully!")
            print(f"Essential files for web server are preserved.")
            print(f"Documents and preprocessing files are preserved as requested.")
        else:
            print(f"\n⚠️ No files were removed.")
    else:
        print(f"\n❌ Cleanup cancelled by user.")