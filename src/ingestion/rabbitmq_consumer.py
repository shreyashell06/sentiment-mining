"""RabbitMQ consumer for feedback data ingestion."""
import pika
import json
import logging
from typing import Callable, Optional

from src.utils.config_loader import get_config

logger = logging.getLogger(__name__)


class RabbitMQFeedbackConsumer:
    """RabbitMQ consumer for feedback data."""
    
    def __init__(self, callback: Optional[Callable] = None):
        """Initialize RabbitMQ consumer."""
        config = get_config()
        rabbitmq_config = config['message_queue']['rabbitmq']
        
        self.host = rabbitmq_config['host']
        self.port = rabbitmq_config['port']
        self.queue = rabbitmq_config['queue']
        self.exchange = rabbitmq_config.get('exchange', '')
        self.callback = callback
        
        # Create connection
        self.connection = pika.BlockingConnection(
            pika.ConnectionParameters(host=self.host, port=self.port)
        )
        self.channel = self.connection.channel()
        
        # Declare queue
        self.channel.queue_declare(queue=self.queue, durable=True)
        
        logger.info(f"RabbitMQ consumer initialized for queue: {self.queue}")
    
    def _process_message(self, ch, method, properties, body):
        """Process received message."""
        try:
            data = json.loads(body.decode('utf-8'))
            logger.info(f"Received message: {data}")
            
            if self.callback:
                self.callback(data)
            else:
                logger.warning("No callback function provided")
            
            ch.basic_ack(delivery_tag=method.delivery_tag)
            
        except Exception as e:
            logger.error(f"Error processing message: {e}")
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)
    
    def consume(self):
        """Start consuming messages."""
        logger.info("Starting RabbitMQ consumer...")
        
        self.channel.basic_qos(prefetch_count=1)
        self.channel.basic_consume(
            queue=self.queue,
            on_message_callback=self._process_message
        )
        
        try:
            self.channel.start_consuming()
        except KeyboardInterrupt:
            logger.info("Stopping RabbitMQ consumer...")
            self.channel.stop_consuming()
            self.connection.close()
    
    def close(self):
        """Close the connection."""
        if self.connection and not self.connection.is_closed:
            self.connection.close()




