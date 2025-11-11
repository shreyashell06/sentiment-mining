"""Initialize database tables."""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.database.postgres_connector import PostgreSQLConnector
from src.database.models import Base
from src.utils.config_loader import get_config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def init_database():
    """Initialize database tables."""
    try:
        config = get_config()
        connector = PostgreSQLConnector(config)
        
        # Create all tables
        Base.metadata.create_all(bind=connector.engine)
        logger.info("Database tables created successfully")
        
        # Test connection
        if connector.test_connection():
            logger.info("Database initialization complete")
        else:
            logger.error("Database connection test failed")
            
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
        raise


if __name__ == "__main__":
    init_database()




