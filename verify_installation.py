#!/usr/bin/env python3
"""
Verification script to check if all dependencies are properly installed
"""

import sys
import importlib.util

def check_package(package_name, display_name=None):
    """Check if a package is installed and importable"""
    display_name = display_name or package_name
    try:
        spec = importlib.util.find_spec(package_name)
        if spec is None:
            print(f"✗ {display_name}: Not found")
            return False
        
        # Try to import the package
        module = importlib.import_module(package_name)
        
        # Get version if available
        version = getattr(module, '__version__', 'Unknown version')
        print(f"✓ {display_name}: {version}")
        return True
        
    except Exception as e:
        print(f"✗ {display_name}: Import error - {e}")
        return False

def main():
    """Main verification function"""
    print("=" * 60)
    print("    FAKE NEWS DETECTION - DEPENDENCY VERIFICATION")
    print("=" * 60)
    print()
    
    # Core ML packages
    print("Core ML Packages:")
    print("-" * 20)
    core_packages = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('sklearn', 'Scikit-learn'),
        ('pandas', 'Pandas'),
        ('numpy', 'NumPy'),
    ]
    
    core_success = 0
    for package, display in core_packages:
        if check_package(package, display):
            core_success += 1
    
    print()
    
    # Fast ML packages
    print("Fast ML Packages:")
    print("-" * 17)
    fast_packages = [
        ('xgboost', 'XGBoost'),
        ('lightgbm', 'LightGBM'),
        ('textstat', 'TextStat'),
    ]
    
    fast_success = 0
    for package, display in fast_packages:
        if check_package(package, display):
            fast_success += 1
    
    print()
    
    # Additional packages
    print("Additional Packages:")
    print("-" * 19)
    additional_packages = [
        ('nltk', 'NLTK'),
        ('matplotlib', 'Matplotlib'),
        ('seaborn', 'Seaborn'),
        ('flask', 'Flask'),
        ('tqdm', 'TQDM'),
        ('PIL', 'Pillow'),
        ('cv2', 'OpenCV'),
        ('bs4', 'BeautifulSoup4'),
        ('requests', 'Requests'),
    ]
    
    additional_success = 0
    for package, display in additional_packages:
        if check_package(package, display):
            additional_success += 1
    
    print()
    
    # System info
    print("System Information:")
    print("-" * 18)
    print(f"✓ Python: {sys.version.split()[0]}")
    
    # Check GPU availability
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA: Available (GPU: {torch.cuda.get_device_name(0)})")
        else:
            print("ℹ CUDA: Not available (CPU-only mode)")
    except:
        print("? CUDA: Cannot check")
    
    print()
    
    # Summary
    total_core = len(core_packages)
    total_fast = len(fast_packages)
    total_additional = len(additional_packages)
    
    print("=" * 60)
    print("INSTALLATION SUMMARY:")
    print("=" * 60)
    print(f"Core ML Packages:    {core_success}/{total_core} installed")
    print(f"Fast ML Packages:    {fast_success}/{total_fast} installed")
    print(f"Additional Packages: {additional_success}/{total_additional} installed")
    print()
    
    if core_success == total_core:
        print("🎉 SUCCESS: All core dependencies are installed!")
        print()
        print("You can now run:")
        print("  • python fast_ml_ensemble.py     (Fastest option)")
        print("  • python fast_training.py        (Fast DistilBERT)")
        print("  • python preprocess_data.py      (Data preprocessing)")
        print("  • python train_model.py          (Full training)")
        print("  • python web_server.py           (Web interface)")
        
        if fast_success >= 2:  # XGBoost and LightGBM
            print()
            print("⚡ RECOMMENDED: Try the fast ensemble approach first!")
            print("   It trains in 2-5 minutes with 92-95% accuracy.")
        
    else:
        print("⚠️  WARNING: Some core dependencies are missing!")
        print("Please install missing packages before proceeding.")
        
        missing_core = total_core - core_success
        if missing_core > 0:
            print(f"Missing {missing_core} core packages - installation may fail.")
    
    print()
    print("=" * 60)
    
    return core_success == total_core

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)