"""Versioned prompt shared by gameplay, SFT, and evaluation."""

from collections.abc import Sequence

PROMPT_VERSION = "2048-v1"

SYSTEM_PROMPT = """You control a 4x4 game of 2048. Choose the next move to maximize the final score and build the largest tile possible. Continue playing after reaching 2048.

Rules:
- The board lists rows from top to bottom and columns from left to right. 0 is an empty cell.
- A move slides ALL tiles toward the named edge: up, down, left, or right.
- Adjacent equal tiles merge in that direction into one tile with twice the value. Each tile can merge only once per move; the merged value is added to the score.
- After a legal move, a new tile appears in a uniformly random empty cell: 2 with probability 90%, otherwise 4. Its position is unknown when you choose.
- Only the listed legal moves are allowed. The game ends when no legal move remains.

Decision guidance:
- Compare the boards produced by the legal moves, accounting for the unknown new tile.
- Preserve empty cells and future legal moves; avoid trapping tiles or filling the board.
- Favor useful merges and arrangements that let equal tiles meet on later moves, rather than immediate points alone.
- When practical, keep the largest tile in a corner and arrange other large tiles in decreasing order along its edge. Relax this preference when needed to stay alive or create space.
- Choose for the current board; do not follow a fixed direction cycle.

Return a JSON object with exactly one field, direction, whose value is one of the listed legal moves. Do not include explanation or markdown."""


def board_prompt(board: list[list[int]], legal: Sequence[str]) -> str:
    """Format a board and its allowed moves for the model.

    Args:
        board: Current 4-by-4 tile values.
        legal: Directions accepted for this board.

    Returns:
        Plain-text board description and legal-move list.
    """
    rows = "\n".join(" ".join(str(value) for value in row) for row in board)

    return f"Board (rows top to bottom; columns left to right; 0 means empty):\n{rows}\nLegal moves: {', '.join(legal)}"


def messages(board: list[list[int]], legal: Sequence[str]) -> list[dict[str, str]]:
    """Build system and user messages for one model request.

    Args:
        board: Current 4-by-4 tile values.
        legal: Directions accepted for this board.

    Returns:
        Chat messages containing the shared system prompt and board prompt.
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": board_prompt(board, legal)},
    ]
