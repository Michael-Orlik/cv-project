# Handwritten Text to Markdown

An educational Python CLI MVP that converts JPEG/PNG images of English
handwriting into Markdown using Microsoft TrOCR.

## Example

![Handwritten input and OCR output in the terminal](assets/ocr-demo.png)

## Setup

Requires Python 3.12 and uv.

```bash
git clone https://github.com/Michael-Orlik/cv-project.git
cd cv-project
uv sync --locked
```

## Usage

Run from the project root, replacing `note.jpg` with your image path:

```bash
uv run python main.py note.jpg output/result.md \
    --segment-page --recognize-page --lines-output output/lines
```

The first OCR run downloads approximately 2.23 GB of model weights
(`microsoft/trocr-large-handwritten`) to the Hugging Face cache outside
this repository. Later runs reuse the cache. Recognition runs on CPU.

## Output

- `output/result.md` — recognized text in UTF-8.
- `output/lines/line-01.png`, etc. — detected line crops for inspection.

Output directories are created automatically; existing output files are overwritten.
Raw OCR lines are also printed to the terminal.

Text cleanup fixes spacing around punctuation and joins source lines.
Common words such as `Our`, `The`, and `And` are lowercased at a line boundary
when the previous line has no final `.`, `!`, or `?`. Other words retain their case.
A line ends a paragraph when it ends with a period and its right margin is
at least 10 percentage points greater than the page's median right margin.
Paragraphs are separated by a blank line.

## Other modes

The CLI also supports manual line recognition, segmentation without OCR,
image metadata, and Otsu/adaptive binarization. See available arguments:

```bash
uv run python main.py --help
```

## Limitations

Intended for single-column English handwriting. Grid lines, shadows, and short
or faint text can cause missed or incorrectly cropped lines. OCR and paragraph
boundaries may be inaccurate; review the result against the source image.

Heading/list reconstruction and spelling correction are not implemented.
Spacing cleanup is intended for prose; URLs, email addresses, and code may be altered.
