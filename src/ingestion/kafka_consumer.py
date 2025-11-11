"""Kafka consumer for feedback data ingestion."""
from kafka import KafkaConsumer
import json
import logging
from typing import Callable, Optional

from src.utils.config_loader import get_config

logger = logging.getLogger(__name__)


class KafkaFeedbackConsumer:
    """Kafka consumer for feedback data."""
    
    def __init__(self, callback: Optional[Callable] = None):
        """Initialize Kafka consumer."""
        config = get_config()
        kafka_config = config['message_queue']['kafka']
        
        self.bootstrap_servers = kafka_config['bootstrap_servers']
        self.topic = kafka_config['topic']
        self.consumer_group = kafka_config['consumer_group']
        self.callback = callback
        
        self.consumer = KafkaConsumer(
            self.topic,
            bootstrap_servers=self.bootstrap_servers,
            group_id=self.consumer_group,
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            auto_offset_reset='earliest',
            enable_auto_commit=True
        )
        
        logger.info(f"Kafka consumer initialized for topic: {self.topic}")
    
    def consume(self):
        """Start consuming messages."""
        logger.info("Starting Kafka consumer...")
        try:
            for message in self.consumer:
                try:
                    data = message.value
                    logger.info(f"Received message: {data}")
                    
                    if self.callback:
                        self.callback(data)
                    else:
                        logger.warning("No callback function provided")
                        
                except Exception as e:
                    logger.error(f"Error processing message: {e}")
                    
        except KeyboardInterrupt:
            logger.info("Stopping Kafka consumer...")
        finally:
            self.consumer.close()
    
    def close(self):
        """Close the consumer."""
        self.consumer.close()




