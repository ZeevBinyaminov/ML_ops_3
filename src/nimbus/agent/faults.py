import threading

from nimbus.common.settings import DEFAULT_NAMESPACE

APP_FAULTS = {
    "stale_vector_memory",
    "vector_store_down",
    "llm_429",
    "llm_500",
    "llm_timeout",
    "llm_bad_tool_call",
    "llm_slow_stream",
    "llm_loop_tool_calls",
}


class FaultRegistry:
    def __init__(self):
        self._faults: dict[tuple[str, str], dict] = {}
        self._lock = threading.Lock()

    def set(self, namespace: str, fault_type: str, count: int, params: dict | None = None) -> None:
        if namespace == DEFAULT_NAMESPACE:
            raise ValueError("faults are not allowed in the main namespace")
        if fault_type not in APP_FAULTS:
            raise ValueError(f"unknown fault {fault_type}")
        with self._lock:
            self._faults[(namespace, fault_type)] = {"remaining": count, "params": params or {}}

    def take(self, namespace: str, fault_type: str) -> dict | None:
        with self._lock:
            fault = self._faults.get((namespace, fault_type))
            if not fault or fault["remaining"] <= 0:
                return None
            fault["remaining"] -= 1
            return fault["params"]

    def active(self, namespace: str, fault_type: str) -> bool:
        with self._lock:
            fault = self._faults.get((namespace, fault_type))
            return bool(fault and fault["remaining"] > 0)

    def clear(self, namespace: str) -> None:
        with self._lock:
            for key in [k for k in self._faults if k[0] == namespace]:
                del self._faults[key]


faults = FaultRegistry()
