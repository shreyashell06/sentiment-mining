"""Test database and service connections."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from src.database.postgres_connector import PostgreSQLConnector
from src.database.mongodb_connector import MongoDBConnector
from src.utils.config_loader import get_config
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_postgres():
    """Test PostgreSQL connection."""
    print("\n" + "="*60)
    print("Testing PostgreSQL Connection")
    print("="*60)
    
    try:
        connector = PostgreSQLConnector()
        if connector.test_connection():
            print("✓ PostgreSQL connection successful")
            return True
        else:
            print("✗ PostgreSQL connection failed")
            return False
    except Exception as e:
        print(f"✗ PostgreSQL connection error: {e}")
        return False


def test_mongodb():
    """Test MongoDB connection."""
    print("\n" + "="*60)
    print("Testing MongoDB Connection")
    print("="*60)
    
    try:
        connector = MongoDBConnector()
        if connector.test_connection():
            print("✓ MongoDB connection successful")
            return True
        else:
            print("✗ MongoDB connection failed")
            return False
    except Exception as e:
        print(f"✗ MongoDB connection error: {e}")
        return False


def test_config():
    """Test configuration loading."""
    print("\n" + "="*60)
    print("Testing Configuration")
    print("="*60)
    
    try:
        config = get_config()
        print("✓ Configuration loaded successfully")
        print(f"  Model: {config['model']['name']}")
        print(f"  Device: {config['model']['device']}")
        print(f"  Message Queue: {config['message_queue']['type']}")
        return True
    except Exception as e:
        print(f"✗ Configuration error: {e}")
        return False


def main():
    """Run all connection tests."""
    print("="*60)
    print("Connection Tests")
    print("="*60)
    
    results = {}
    
    # Test configuration
    results['config'] = test_config()
    
    # Test PostgreSQL
    results['postgres'] = test_postgres()
    
    # Test MongoDB (optional)
    try:
        results['mongodb'] = test_mongodb()
    except Exception as e:
        print(f"\nNote: MongoDB test skipped - {e}")
        results['mongodb'] = None
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    for service, result in results.items():
        if result is None:
            status = "Skipped"
        elif result:
            status = "✓ Pass"
        else:
            status = "✗ Fail"
        print(f"{service.upper():15} : {status}")
    
    if all(r for r in results.values() if r is not None):
        print("\n✓ All tests passed!")
    else:
        print("\n⚠ Some tests failed. Please check your configuration.")


if __name__ == "__main__":
    main()




