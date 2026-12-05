# Modified By: Callam
# Project: Lotto Generator
# Purpose: Stage 2 progress drawer
# Description:
#   - Draws one status block in place.
#   - Does not search. Does not print paragraphs.
#   - Lanes: brief, papers, docs, reading, judge.
#   - A lane is waiting, running, done, or failed.

import sys
from typing import Dict


LANES = ("brief", "papers", "docs", "reading", "judge")  # Draw order
BAR_WIDTH = 10                                           # Hash marks in a lane


class Progress:
    """Redraw one block. The caller yields a status. This only draws."""

    def __init__(self) -> None:
        self._drawn = 0                # Lines currently on screen

    def draw(self, title: str, state: Dict[str, str]) -> None:
        """Overwrite the block. state maps a lane to a short status."""
        lines = [title]                # First line is the file name
        for lane in LANES:
            status = state.get(lane, "waiting")
            filled = self._fill(lane, status)
            bar = "#" * filled + "-" * (BAR_WIDTH - filled)
            lines.append(f"[{bar}] {lane:<10} {status}")
        block = "\n".join(lines)
        if self._drawn:                # Move up and clear the old block
            sys.stdout.write(f"\033[{self._drawn}A")
        for line in lines:
            sys.stdout.write("\r\033[2K" + line + "\n")
        sys.stdout.flush()
        self._drawn = len(lines)       # So the next draw covers these

    def finish(self) -> None:
        """Leave the last block in place and release the cursor."""
        if self._drawn:
            sys.stdout.write("\n")
            sys.stdout.flush()
        self._drawn = 0

    @staticmethod
    def _fill(lane: str, status: str) -> int:
        """Hash count for a lane. done is full. waiting is empty."""
        if status == "done":
            return BAR_WIDTH
        if status == "failed":
            return BAR_WIDTH
        if status == "waiting":
            return 0
        if lane == "brief":
            return 4
        if lane == "papers":
            return 6
        if lane == "docs":
            return 3
        if lane == "reading":
            return 8
        return 2                       # judge is waiting or running
