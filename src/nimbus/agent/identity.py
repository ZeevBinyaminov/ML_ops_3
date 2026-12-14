from dataclasses import dataclass, field


@dataclass(frozen=True)
class Identity:
    user_id: str
    tenant_id: str
    role: str
    namespace: str
    token: str = field(repr=False, compare=False)

    def public(self) -> dict:
        return {"user_id": self.user_id, "tenant_id": self.tenant_id, "role": self.role, "namespace": self.namespace}
