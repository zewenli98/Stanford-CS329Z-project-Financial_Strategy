"""Four memory types from the CS329Z agent-memory lecture, for one user.

Working memory is the current tool context and is not stored. Episodic memory
keeps completed sessions. Semantic memory keeps a masked id only after it
misses the high-low cap twice inside the window. Procedural memory is the
skill that follows from that repeated miss. Older episodes are forgotten.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Episode:
    session: str
    holdings: tuple[tuple[str, float], ...]
    return_hit: bool
    volatility_hit: bool


class AllocationMemory:
    def __init__(self, window: int = 5, skill_support: int = 2) -> None:
        if window < 1 or skill_support < 2:
            raise ValueError("memory needs a positive window and at least two supporting misses")
        self.window = window
        self.skill_support = skill_support
        self.episodes: list[Episode] = []

    def remember(self, episode: Episode) -> None:
        self.episodes.append(episode)
        if len(self.episodes) > self.window:
            self.episodes = self.episodes[-self.window :]

    def context(self) -> dict:
        misses: dict[str, int] = {}
        for episode in self.episodes:
            if episode.volatility_hit:
                continue
            for alias, _weight in episode.holdings:
                misses[alias] = misses.get(alias, 0) + 1
        semantic = [
            {"alias": alias, "range_misses": count}
            for alias, count in sorted(misses.items())
            if count >= self.skill_support
        ]
        procedural = [
            {
                "alias": note["alias"],
                "instruction": (
                    f"Do not hold {note['alias']} unless screen shows its trailing "
                    "high-low range fits today's cap."
                ),
            }
            for note in semantic
        ]
        return {
            "episodic": [
                {
                    "session": episode.session,
                    "holdings": list(episode.holdings),
                    "return_hit": episode.return_hit,
                    "volatility_hit": episode.volatility_hit,
                }
                for episode in self.episodes
            ],
            "semantic": semantic,
            "procedural": procedural,
        }

    def prompt_block(self) -> str:
        """Text safe to show the model. Callers must store masked ids, not tickers."""

        current = self.context()
        if not current["episodic"]:
            return "Memory: no completed session yet."
        lines = ["Episodic memory:"]
        for episode in current["episodic"]:
            held = ", ".join(f"{alias} {weight:.2f}" for alias, weight in episode["holdings"])
            lines.append(
                f"- {episode['session']}: held {held or 'cash'}; "
                f"return {'hit' if episode['return_hit'] else 'miss'}; "
                f"range {'hit' if episode['volatility_hit'] else 'miss'}"
            )
        if current["semantic"]:
            lines.append("Semantic memory:")
            for note in current["semantic"]:
                lines.append(
                    f"- {note['alias']} exceeded the high-low cap on "
                    f"{note['range_misses']} completed sessions"
                )
        else:
            lines.append("Semantic memory: none. One miss is not a stable fact.")
        if current["procedural"]:
            lines.append("Procedural memory:")
            lines.extend(f"- {skill['instruction']}" for skill in current["procedural"])
        else:
            lines.append("Procedural memory: none.")
        return "\n".join(lines)
