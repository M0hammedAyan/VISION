"""Shared lock to keep local model inference serialized."""

from threading import RLock

LOCAL_INFERENCE_LOCK = RLock()
