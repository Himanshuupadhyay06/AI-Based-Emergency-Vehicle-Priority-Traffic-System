
from collections import deque


class FCFSQueue:
    """FIFO queue for emergency vehicles awaiting priority service."""

    def __init__(self):
        self._queue = deque()
        self._queued_ids = set()
        self._active_id = None
        self._served_ids = set()

    def request_priority(self, vehicle_id):
        vehicle_id = str(vehicle_id).strip()

        if not vehicle_id:
            raise ValueError("vehicle_id cannot be empty")

        if (
            vehicle_id == self._active_id
            or vehicle_id in self._queued_ids
            or vehicle_id in self._served_ids
        ):
            return False

        self._queue.append(vehicle_id)
        self._queued_ids.add(vehicle_id)
        return True

    def next_vehicle(self):
        if self._active_id is not None:
            return self._active_id

        if not self._queue:
            return None

        self._active_id = self._queue.popleft()
        self._queued_ids.remove(self._active_id)
        return self._active_id

    def mark_cleared(self, vehicle_id):
        vehicle_id = str(vehicle_id)

        if vehicle_id != self._active_id:
            return False

        self._served_ids.add(vehicle_id)
        self._active_id = None
        return True

    def pending_vehicles(self):
        return list(self._queue)

    @property
    def active_vehicle(self):
        return self._active_id

    @property
    def served_vehicles(self):
        return sorted(self._served_ids)

