"""Clean OCR spacing and group page lines into paragraphs."""

import re
from statistics import median


# Extra right margin required to finish a paragraph, as a page-width fraction.
PARAGRAPH_MARGIN_DELTA = 0.10


def normalize_text(text: str) -> str:
    """Clean punctuation spacing without splitting numeric separators."""
    # Collapse whitespace and remove spaces before punctuation.
    text = " ".join(text.split())
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)

    result = []
    for index, character in enumerate(text):
        result.append(character)
        if character not in ".,;:!?" or index + 1 == len(text):
            continue

        next_character = text[index + 1]
        previous_character = text[index - 1] if index > 0 else ""

        # Keep separators inside numbers such as 3.14, 1,000, and 12:30.
        between_digits = (
            previous_character.isdigit() and next_character.isdigit()
        )
        if next_character.isalnum() and not between_digits:
            result.append(" ")

    return "".join(result)


def build_paragraphs(
    lines: list[str],
    boxes: list[tuple[int, int, int, int]],
    page_width: int,
) -> list[str]:
    """Group lines using a final period and extra space at the right edge.

    Raises:
        ValueError: If line and box counts differ or page width is invalid.
    """
    if len(lines) != len(boxes):
        raise ValueError("Each recognized line must have a matching box.")
    if page_width <= 0:
        raise ValueError("Page width must be positive.")

    # Skip empty OCR results together with their corresponding coordinates.
    line_data = []
    for text, box in zip(lines, boxes):
        cleaned_text = normalize_text(text)
        if cleaned_text:
            right_margin = page_width - box[2]
            line_data.append((cleaned_text, right_margin))

    if not line_data:
        return []

    # Compare pixel distances to avoid subtracting rounded percentage values.
    typical_margin = median(margin for _, margin in line_data)
    extra_margin = page_width * PARAGRAPH_MARGIN_DELTA

    paragraphs = []
    current_lines = []
    for text, right_margin in line_data:
        current_lines.append(text)
        if (
            text.endswith(".")
            and right_margin >= typical_margin + extra_margin
        ):
            # Clean again if a source line started with punctuation.
            paragraphs.append(normalize_text(" ".join(current_lines)))
            current_lines = []

    # Preserve the final paragraph even when it has no closing period.
    if current_lines:
        paragraphs.append(normalize_text(" ".join(current_lines)))

    return paragraphs
