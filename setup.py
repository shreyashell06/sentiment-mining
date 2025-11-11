"""Setup script for the project."""
import subprocess
import sys
from pathlib import Path


def run_command(command, description):
    """Run a shell command."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {command}")
    print('='*60)
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            capture_output=True,
            text=True
        )
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error: {e.stderr}")
        return False


def main():
    """Main setup function."""
    print("="*60)
    print("E-Consultation Feedback Analysis - Setup")
    print("="*60)
    
    # Check Python version
    python_version = sys.version_info
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 8):
        print("Error: Python 3.8 or higher is required")
        sys.exit(1)
    
    print(f"Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Install dependencies
    if not run_command("pip install -r requirements.txt", "Installing dependencies"):
        print("Failed to install dependencies")
        sys.exit(1)
    
    # Check if .env exists
    env_file = Path(".env")
    env_template = Path("env_template.txt")
    
    if not env_file.exists():
        if env_template.exists():
            print("\n" + "="*60)
            print("IMPORTANT: .env file not found!")
            print("="*60)
            print("Please copy env_template.txt to .env and fill in your credentials:")
            print("  cp env_template.txt .env")
            print("  # Then edit .env with your database credentials")
        else:
            print("\nWarning: .env file not found. Please create it with your credentials.")
    else:
        print("\n✓ .env file found")
    
    # Initialize database
    print("\n" + "="*60)
    print("Next steps:")
    print("="*60)
    print("1. Make sure PostgreSQL and MongoDB are running")
    print("2. Update .env file with your database credentials")
    print("3. Initialize database: python src/database/init_db.py")
    print("4. Run the dashboard: streamlit run dashboard/main.py")
    print("5. (Optional) Start ingestion service: python src/ingestion/ingestion_service.py")
    print("\nFor examples, run: python example_usage.py")


if __name__ == "__main__":
    main()




