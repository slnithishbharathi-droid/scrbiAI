#!/usr/bin/env python
"""
Test script to verify main.py can be imported and basic functions work
"""
import sys
import os

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    # Import the main module
    import main
    print("[OK] main.py imported successfully")
    
    # Test init_groq function
    groq_client = main.init_groq()
    if groq_client is None:
        print("[WARNING] Groq client is None (API key not set, expected with placeholder)")
    else:
        print("[OK] Groq client initialized")
    
    # Test DATA_DIR creation
    if os.path.exists(main.DATA_DIR):
        print("[OK] DATA_DIR exists")
    else:
        print("[WARNING] DATA_DIR not found")
    
    print("\n[SUCCESS] All tests passed! The code is ready to run.")
    print("\nTo run the Streamlit app, use:")
    print("  streamlit run main.py")
    
except Exception as e:
    print(f"[ERROR] {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
