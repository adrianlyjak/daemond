"""Host-local durable agent workers."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("daemond")
except PackageNotFoundError:
    # Allow imports from an unpackaged source tree.
    __version__ = "0+unknown"

from .models import Event, InboxMessage, Worker
from .supervisor import Supervisor

__all__ = ["Event", "InboxMessage", "Supervisor", "Worker", "__version__"]
