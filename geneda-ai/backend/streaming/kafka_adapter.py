"""
Aventra Shield / GenEDA — Kafka Stream Transport Adapter
Optional adapter for streaming SyntheticEvents directly to Apache Kafka topics.
"""

import json
import logging
from typing import Optional, Dict, Any
from .stream_models import SyntheticEvent

logger = logging.getLogger(__name__)


class KafkaStreamAdapter:
    """Publishes SyntheticEvents to a Kafka topic."""

    def __init__(self, bootstrap_servers: str = "localhost:9092", topic: str = "synthetic-events"):
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.producer = None
        self.is_connected = False
        self._init_producer()

    def _init_producer(self):
        try:
            from kafka import KafkaProducer
            self.producer = KafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                key_serializer=lambda k: str(k).encode('utf-8') if k else None
            )
            self.is_connected = True
            logger.info(f"[KAFKA ADAPTER] Connected to Kafka at {self.bootstrap_servers}, topic: {self.topic}")
        except ImportError:
            logger.warning("[KAFKA ADAPTER] kafka-python not installed. Run `pip install kafka-python` to enable Kafka streaming.")
        except Exception as e:
            logger.warning(f"[KAFKA ADAPTER] Could not connect to Kafka: {e}")

    def publish_event(self, event: SyntheticEvent):
        """Sends an event to Kafka topic with key=event.event_id."""
        if not self.producer or not self.is_connected:
            return
            
        try:
            payload = event.model_dump()
            self.producer.send(self.topic, key=event.event_id, value=payload)
        except Exception as e:
            logger.error(f"[KAFKA ADAPTER] Error publishing event {event.event_id}: {e}")

    def close(self):
        if self.producer:
            try:
                self.producer.flush()
                self.producer.close()
            except Exception:
                pass
