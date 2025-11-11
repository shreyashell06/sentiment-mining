"""Check training status and progress."""
import os
import time
from pathlib import Path

print("=" * 60)
print("Training Status Monitor")
print("=" * 60)

# Check if models are being trained
sentiment_dir = Path("./models/sentiment")
urgency_dir = Path("./models/urgency")

print("\nModel Directories:")
print(f"Sentiment: {sentiment_dir.exists() and any(sentiment_dir.iterdir())}")
print(f"Urgency: {urgency_dir.exists() and any(urgency_dir.iterdir())}")

# Check for training logs
print("\nTraining Logs:")
if sentiment_dir.exists():
    log_dir = sentiment_dir / "logs"
    if log_dir.exists():
        print(f"  Sentiment logs: {log_dir}")
        # List recent log files
        log_files = list(log_dir.glob("*.log"))
        if log_files:
            print(f"  Found {len(log_files)} log files")
            for log_file in sorted(log_files)[-3:]:
                print(f"    - {log_file.name}")

if urgency_dir.exists():
    log_dir = urgency_dir / "logs"
    if log_dir.exists():
        print(f"  Urgency logs: {log_dir}")
        log_files = list(log_dir.glob("*.log"))
        if log_files:
            print(f"  Found {len(log_files)} log files")
            for log_file in sorted(log_files)[-3:]:
                print(f"    - {log_file.name}")

# Check running Python processes
print("\nRunning Processes:")
try:
    import subprocess
    result = subprocess.run(
        ["powershell", "-Command", "Get-Process python -ErrorAction SilentlyContinue | Select-Object Id, StartTime, CPU | Format-Table"],
        capture_output=True,
        text=True,
        timeout=5
    )
    if result.stdout:
        print(result.stdout)
    else:
        print("  No Python processes found (or check failed)")
except:
    print("  Could not check processes")

print("\n" + "=" * 60)
print("Training is running in the background")
print("Check the terminal/console for detailed progress")
print("Models will be saved to ./models/ when complete")
print("=" * 60)

