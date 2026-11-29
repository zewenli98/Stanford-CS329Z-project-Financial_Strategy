"""Course memory: one miss is episodic, a repeated miss becomes a skill, then it expires."""

from financial_strategy.portfolio.memory import AllocationMemory, Episode


def _miss(session: str, alias: str) -> Episode:
    return Episode(session, ((alias, 1.0),), return_hit=True, volatility_hit=False)


def test_one_miss_stays_episodic_and_does_not_become_a_skill() -> None:
    memory = AllocationMemory()
    memory.remember(_miss("2026-10-28", "company_0004"))
    current = memory.context()
    assert current["episodic"][0]["session"] == "2026-10-28"
    assert current["semantic"] == []
    assert current["procedural"] == []
    assert "Do not hold" not in memory.prompt_block()


def test_two_misses_become_semantic_and_procedural_memory() -> None:
    memory = AllocationMemory()
    memory.remember(_miss("2026-10-28", "company_0004"))
    memory.remember(_miss("2026-10-29", "company_0004"))
    current = memory.context()
    assert current["semantic"] == [{"alias": "company_0004", "range_misses": 2}]
    assert "company_0004" in current["procedural"][0]["instruction"]


def test_a_miss_outside_the_window_is_forgotten() -> None:
    memory = AllocationMemory(window=2)
    memory.remember(_miss("2026-10-28", "company_0004"))
    memory.remember(_miss("2026-10-29", "company_0004"))
    memory.remember(Episode("2026-10-30", (), return_hit=True, volatility_hit=True))
    assert memory.context()["semantic"] == []
    assert [item["session"] for item in memory.context()["episodic"]] == [
        "2026-10-29",
        "2026-10-30",
    ]
