"""MongoDB database connector for raw comments."""
from pymongo import MongoClient
from pymongo.database import Database
from typing import Optional, Dict
import logging

from src.utils.config_loader import get_config

logger = logging.getLogger(__name__)


class MongoDBConnector:
    """MongoDB database connector class."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize MongoDB connection."""
        if config is None:
            config = get_config()
        
        mongo_config = config['database']['mongodb']
        
        self.client = MongoClient(
            host=mongo_config['host'],
            port=mongo_config['port']
        )
        
        self.db: Database = self.client[mongo_config['database']]
        self.collection = self.db['raw_feedback']
    
    def insert_feedback(self, feedback_data: Dict) -> str:
        """Insert raw feedback data into MongoDB."""
        result = self.collection.insert_one(feedback_data)
        return str(result.inserted_id)
    
    def get_feedback(self, feedback_id: str) -> Optional[Dict]:
        """Retrieve feedback by ID."""
        from bson import ObjectId
        return self.collection.find_one({"_id": ObjectId(feedback_id)})
    
    def test_connection(self) -> bool:
        """Test MongoDB connection."""
        try:
            self.client.admin.command('ping')
            logger.info("MongoDB connection successful")
            return True
        except Exception as e:
            logger.error(f"MongoDB connection failed: {e}")
            return False




