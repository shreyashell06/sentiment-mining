"""Initialize database and test analytics."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from src.database.postgres_connector import PostgreSQLConnector
from src.database.models import Base
from src.utils.config_loader import get_config

print("Initializing database...")
print("=" * 50)

try:
    config = get_config()
    connector = PostgreSQLConnector(config)
    
    # Create tables
    print("Creating database tables...")
    Base.metadata.create_all(bind=connector.engine)
    print("✅ Database tables created!")
    
    # Test connection
    print("\nTesting database connection...")
    if connector.test_connection():
        print("✅ Database connection successful!")
    else:
        print("❌ Database connection failed!")
    
    print("\n✅ Database is ready!")
    print("\nYou can now:")
    print("1. Use the 'Analyze Text' tab in the dashboard")
    print("2. Run: python quick_process.py 200")
    print("3. View analytics in the dashboard")
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()


