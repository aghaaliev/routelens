class MemoryRedis:
    def __init__(self) -> None:
        self.values: dict[str, bytes | str] = {}
        self.lookups: list[str] = []
        self.writes: list[tuple[str, int]] = []

    async def get(self, key: str) -> bytes | str | None:
        self.lookups.append(key)
        return self.values.get(key)

    async def set(self, key: str, value: bytes | str, *, ex: int) -> bool:
        self.writes.append((key, ex))
        self.values[key] = value
        return True
