"""Main ingestion service that routes to appropriate message queue."""
import logging
from typing import Callable

from src.utils.config_loader import get_config
from src.ingestion.kafka_consumer import KafkaFeedbackConsumer
from src.ingestion.rabbitmq_consumer import RabbitMQFeedbackConsumer
from src.nlp.pipeline import NLPPipeline

logger = logging.getLogger(__name__)


class IngestionService:
    """Main ingestion service."""
    
    def __init__(self):
        """Initialize ingestion service."""
        config = get_config()
        self.queue_type = config['message_queue']['type']
        self.nlp_pipeline = NLPPipeline()
        
        # Create consumer based on configuration
        if self.queue_type == "kafka":
            self.consumer = KafkaFeedbackConsumer(callback=self._process_feedback)
        elif self.queue_type == "rabbitmq":
            self.consumer = RabbitMQFeedbackConsumer(callback=self._process_feedback)
        else:
            raise ValueError(f"Unsupported message queue type: {self.queue_type}")
        
        logger.info(f"Ingestion service initialized with {self.queue_type}")
    
    def _process_feedback(self, data: dict):
        """Process feedback data from message queue."""
        try:
            text = data.get('text') or data.get('feedback') or data.get('comment')
            if not text:
                logger.warning("No text found in message data")
                return
            
            metadata = {
                "source": data.get('source', 'message_queue'),
                "category": data.get('category'),
                "user_id": data.get('user_id'),
                "timestamp": data.get('timestamp')
            }
            
            # Process through NLP pipeline
            result = self.nlp_pipeline.process_feedback(text, metadata)
            logger.info(f"Processed feedback: {result['feedback_id']}")
            
        except Exception as e:
            logger.error(f"Error processing feedback: {e}")
    
    def start(self):
        """Start the ingestion service."""
        logger.info("Starting ingestion service...")
        self.consumer.consume()
    
    def stop(self):
        """Stop the ingestion service."""
        logger.info("Stopping ingestion service...")
        self.consumer.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    service = IngestionService()
    try:
        service.start()
    except KeyboardInterrupt:
        service.stop()




