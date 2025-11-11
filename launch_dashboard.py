"""Launch the Streamlit dashboard and show the URL."""
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

print("="*60)
print("Launching Streamlit Dashboard...")
print("="*60)
print("\nThe dashboard will open in your browser at:")
print("👉 http://localhost:8501")
print("\nIf it doesn't open automatically, copy the URL above.")
print("\nPress Ctrl+C to stop the dashboard.")
print("="*60)
print()

# Change to project directory
import os
project_dir = Path(__file__).parent
os.chdir(project_dir)

# Launch streamlit
try:
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", 
        "dashboard/main.py",
        "--server.headless", "true"
    ])
except KeyboardInterrupt:
    print("\n\nDashboard stopped.")




