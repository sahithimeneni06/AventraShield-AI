"""
Backwards-compatibility forwarder for event_scheduler.
"""
from .stream_scheduler import StreamScheduler, EventScheduler

__all__ = ["StreamScheduler", "EventScheduler"]
