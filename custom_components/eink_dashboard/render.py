"""PIL-based rendering engine for e-ink dashboard widgets."""

from __future__ import annotations

import functools
import io
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .const import (
    CALENDAR_LONG_EVENT,
    COLOR_BLACK,
    COLOR_DARK_GRAY,
    COLOR_GRAY,
    COLOR_LIGHT_GRAY,
    COLOR_WHITE,
    DEFAULT_CALENDAR_DAYS,
    DEFAULT_CALENDAR_MAX_EVENTS,
    DEFAULT_DAY_NAMES,
    DEFAULT_MONTH_NAMES,
    DEFAULT_TODAY_LABEL,
    DEFAULT_TOMORROW_LABEL,
    DEFAULT_UNTIL_LABEL,
    FONT_SIZE_CALENDAR,
    FONT_SIZE_DEVICE_BATTERY,
    FONT_SIZE_SENSOR_ROWS,
    FONT_SIZE_STATUS_ICONS,
    FONT_SIZE_TEXT,
    FONT_SIZE_WASTE_SCHEDULE,
    FONT_SIZE_WEATHER,
    PADDING,
    Align,
    WidgetType,
)
from .optimize import optimize_for_eink

_LOGGER = logging.getLogger(__name__)

type Widget = dict[str, Any]
type DisplayConfig = dict[str, Any]
type RendererFn = Callable[[ImageDraw.ImageDraw, Widget, DisplayConfig], None]

_FONTS_DIR = Path(__file__).parent / "fonts"
_ICONS_DIR = Path(__file__).parent / "icons"

_KNOWN_CONDITIONS: frozenset[str] = frozenset(
    {
        "sunny",
        "clear-night",
        "cloudy",
        "partlycloudy",
        "fog",
        "hail",
        "lightning",
        "lightning-rainy",
        "pouring",
        "rainy",
        "snowy",
        "snowy-rainy",
        "windy",
        "windy-variant",
        "exceptional",
    }
)


_FONT_FILES: dict[str, str] = {
    "roboto": "Roboto-Regular.ttf",
    "roboto_medium": "Roboto-Medium.ttf",
    "ibm_plex_mono": "IBMPlexMono-Regular.ttf",
    "noto_sans": "NotoSans-Regular.ttf",
    "noto_emoji": "NotoEmoji-Regular.ttf",
    "noto_symbols": "NotoSansSymbols2-Regular.ttf",
}


def _load_font(
    size: int, medium: bool = False, font: str = "roboto"
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a font at the given pixel size, falling back to PIL default."""
    if medium and font == "roboto":
        font = "roboto_medium"
    return _load_font_cached(max(1, size), font)


@functools.cache
def _load_font_cached(
    size: int, font: str
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a font at the given size (unclamped, cached)."""
    filename = _FONT_FILES.get(font, _FONT_FILES["roboto"])
    ttf_path = _FONTS_DIR / filename
    if ttf_path.exists():
        return ImageFont.truetype(str(ttf_path), size)
    # fall back to roboto if requested font not found
    fallback = _FONTS_DIR / _FONT_FILES["roboto"]
    if fallback.exists():
        return ImageFont.truetype(str(fallback), size)
    return ImageFont.load_default(size)


# Codepoint ranges drawn with the emoji font instead of the text font.
# Roboto and friends have no glyphs there, so without this they come out as
# empty boxes ("tofu").
_EMOJI_RANGES: tuple[tuple[int, int], ...] = (
    (0x1F000, 0x1FAFF),  # pictographs, emoticons, transport, symbols A
    (0x2600, 0x27BF),  # misc symbols and dingbats
    (0x2B00, 0x2BFF),  # misc symbols and arrows
)
# Joiners and modifiers that belong to whichever run precedes them.
_EMOJI_GLUE: frozenset[int] = frozenset({0x200D, 0xFE0E, 0xFE0F, 0x20E3})


def _is_emoji(char: str) -> bool:
    """Return True when the character needs the emoji font."""
    code = ord(char)
    return any(low <= code <= high for low, high in _EMOJI_RANGES)


def _split_runs(text: str) -> list[tuple[str, bool]]:
    """Split text into (chunk, is_emoji) runs for mixed-font drawing.

    Zero-width joiners and variation selectors stick to the run before them
    so emoji sequences such as a flag or a skin tone stay in one piece.
    """
    runs: list[tuple[str, bool]] = []
    for char in text:
        emoji = _is_emoji(char)
        if runs and (ord(char) in _EMOJI_GLUE or runs[-1][1] == emoji):
            runs[-1] = (runs[-1][0] + char, runs[-1][1])
        else:
            runs.append((char, emoji))
    return runs


def _rich_text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    emoji_font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None,
) -> float:
    """Width of text when emoji runs are drawn with the emoji font."""
    if emoji_font is None:
        return draw.textlength(text, font=font)
    return sum(
        draw.textlength(chunk, font=emoji_font if is_emoji else font)
        for chunk, is_emoji in _split_runs(text)
    )


def _draw_rich_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    emoji_font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None,
    fill: int,
) -> float:
    """Draw text, switching to the emoji font for emoji runs.

    Returns the total width drawn.
    """
    if emoji_font is None:
        draw.text(xy, text, fill=fill, font=font)
        return draw.textlength(text, font=font)

    x, y = xy
    for chunk, is_emoji in _split_runs(text):
        chunk_font = emoji_font if is_emoji else font
        draw.text((x, y), chunk, fill=fill, font=chunk_font)
        x += draw.textlength(chunk, font=chunk_font)
    return x - xy[0]


def _emoji_font_for(
    widget: Widget, size: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont | None:
    """Emoji font at the given size, or None when the widget opts out."""
    if widget.get("emoji", True) is False:
        return None
    return _load_font(size, font="noto_emoji")


def _fmt_temp(value: str | float | int) -> str:
    """Format a temperature value, omitting the decimal when it is zero."""
    n = float(value)
    return str(int(n)) if n == int(n) else str(n)


_DETAIL_ICONS: frozenset[str] = frozenset(
    {"humidity", "barometer", "wind", "cloud", "raindrop"}
)


@functools.cache
def _load_icon(
    name: str,
    size: int,
) -> tuple[Image.Image, Image.Image] | None:
    """Load and resize a PNG icon, returning (gray, mask) or None."""
    if name not in _KNOWN_CONDITIONS and name not in _DETAIL_ICONS:
        _LOGGER.debug("_load_icon: %r not in allowlist, skipping", name)
        return None
    path = _ICONS_DIR / f"{name}.png"
    if not path.exists():
        return None
    icon = Image.open(path).convert("RGBA")
    if icon.size != (size, size):
        icon = icon.resize((size, size), Image.Resampling.LANCZOS)
    gray = icon.convert("L")
    mask = icon.split()[3]
    return (gray, mask)


@dataclass(frozen=True, slots=True)
class WidgetMetrics:
    """Proportional layout dimensions derived from a widget's row height.

    All fields are pixel values computed as fixed ratios of the row height,
    with minimum clamps on fields that would become illegible at small sizes.

    Attributes:
        border: Stroke width for card outlines.
        padding: Inner padding between card edge and content.
        radius: Corner radius for rounded card rectangles.
        icon_dia: Diameter of circular status/category icons.
        font_primary: Font size for main labels and values.
        font_secondary: Font size for secondary text (dates, units).
        divider: Thickness of horizontal divider lines between rows.
        inner_gap: Horizontal gap between icon and adjacent text.
        left_bar: Width of the vertical accent bar on card left edges.
    """

    border: int
    padding: int
    radius: int
    icon_dia: int
    font_primary: int
    font_secondary: int
    divider: int
    inner_gap: int
    left_bar: int


def _compute_metrics(row_h: int) -> WidgetMetrics:
    """Compute proportional widget dimensions from a row height.

    Args:
        row_h: Height of a single row in pixels. All layout dimensions
            are derived as fixed ratios of this value.

    Returns:
        A WidgetMetrics instance with all derived pixel sizes.  See
        WidgetMetrics for field descriptions.
    """
    return WidgetMetrics(
        border=max(2, round(row_h * 0.04)),
        padding=round(row_h * 0.21),
        radius=round(row_h * 0.21),
        icon_dia=round(row_h * 0.64),
        font_primary=max(10, round(row_h * 0.32)),
        font_secondary=max(10, round(row_h * 0.25)),
        divider=max(2, round(row_h * 0.07)),
        inner_gap=round(row_h * 0.21),
        left_bar=max(2, round(row_h * 0.07)),
    )


def _draw_card_container(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    m: WidgetMetrics,
    card_style: str = "border",
    grayscale_levels: int = 16,
) -> int:
    """Draw card container decoration and return the content x-offset.

    Renders the card's visual frame based on ``card_style``.  Callers use
    the returned offset to position content so it clears the left bar
    (``"left_bar"``) or starts at the card edge (``"border"`` / ``"none"``).

    Args:
        draw: PIL ImageDraw context.
        x: Left edge of the card area in pixels.
        y: Top edge of the card area in pixels.
        w: Total width of the card area in pixels.
        h: Total height of the card area in pixels.
        m: Pre-computed layout metrics from ``_compute_metrics()``.
        card_style: One of ``"border"``, ``"left_bar"``, or ``"none"``.
        grayscale_levels: Number of gray levels on the display.  When ``<= 2``
            the left bar is widened so the dithered dot pattern is clearly
            visible on 2-level displays.  Pass
            ``config.get("grayscale_levels", 16)`` from the caller.

    Returns:
        Horizontal pixel offset from ``x`` where content should start.
        Zero for ``"border"`` and ``"none"``; positive for ``"left_bar"``.
    """
    if card_style == "border":
        draw.rounded_rectangle(
            [x, y, x + w, y + h],
            radius=m.radius,
            outline=COLOR_BLACK,
            width=m.border,
        )
        return 0
    elif card_style == "left_bar":
        bar_w = m.left_bar
        # On 2-level displays (TRMNL), widen the bar so the dithered dot
        # pattern forms a clearly visible stripe.
        if grayscale_levels <= 2:
            bar_w = max(10, m.left_bar * 3)
        draw.rectangle(
            [x, y, x + bar_w, y + h],
            fill=COLOR_GRAY,
        )
        return bar_w + m.padding
    else:  # "none"
        return 0


def _draw_card_row(
    draw: ImageDraw.ImageDraw,
    img: Image.Image,
    x: int,
    y: int,
    w: int,
    row_h: int,
    m: WidgetMetrics,
    *,
    primary: str,
    secondary: str = "",
    value: str = "",
    icon: tuple[Image.Image, Image.Image] | None = None,
    icon_fill: int = COLOR_GRAY,
) -> None:
    """Draw one row inside a card container.

    Renders a single entity row with a circular icon area on the left,
    primary and optional secondary text in the center, and an optional
    right-aligned value string.  Used by SENSOR_ROWS, WASTE_SCHEDULE,
    PERSON, and ALARM widget renderers.

    Args:
        draw: PIL ImageDraw context for shapes and text.
        img: PIL Image for pasting icon PNGs via ``img.paste()``.
        x: Left edge of the row area in pixels.
        y: Top edge of the row area in pixels.
        w: Width of the row area in pixels.
        row_h: Height of the row in pixels.
        m: Pre-computed layout metrics from ``_compute_metrics()``.
        primary: Main text label (entity friendly name).  Drawn with
            Roboto Medium at ``m.font_primary`` size.
        secondary: Sub-text (state + unit), drawn below primary in gray.
            When empty, primary text is vertically centered alone.
        value: Right-aligned text (e.g. relative date).  Drawn in gray
            at ``m.font_secondary`` size.
        icon: ``(gray, mask)`` tuple from ``_load_icon()``, or
            ``None`` for letter fallback (first letter of
            ``primary``).  Resized internally to 60 % of
            ``m.icon_dia``; pass the raw original-size icon.
        icon_fill: Fill color for the icon circle background.
    """
    font_p = _load_font(m.font_primary, medium=True)
    font_s = _load_font(m.font_secondary)
    icon_x = x + m.padding

    # Draw icon circle, then place the PNG icon or a letter fallback
    # centered inside it.
    circle_y = y + (row_h - m.icon_dia) // 2
    draw.ellipse(
        [icon_x, circle_y, icon_x + m.icon_dia, circle_y + m.icon_dia],
        fill=icon_fill,
    )
    if icon is not None:
        icon_sz = round(m.icon_dia * 0.6)
        gray, mask = icon
        resized_g = gray.resize((icon_sz, icon_sz), Image.Resampling.LANCZOS)
        resized_m = mask.resize((icon_sz, icon_sz), Image.Resampling.LANCZOS)
        offset = (m.icon_dia - icon_sz) // 2
        img.paste(
            resized_g,
            (icon_x + offset, circle_y + offset),
            resized_m,
        )
    else:
        letter = primary[0].upper() if primary else "?"
        font_letter = _load_font(round(m.icon_dia * 0.5))
        # Measure at origin so lw/lh are pure glyph dimensions; font
        # size includes ascender/descender space that would shift the
        # letter off-center inside the circle.
        bbox = draw.textbbox((0, 0), letter, font=font_letter)
        lw, lh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(
            (
                icon_x + (m.icon_dia - lw) // 2,
                circle_y + (m.icon_dia - lh) // 2,
            ),
            letter,
            fill=COLOR_WHITE,
            font=font_letter,
        )
    text_x = icon_x + m.icon_dia + m.inner_gap

    # Text block (vertically centered in row)
    if secondary:
        p_bb = draw.textbbox((0, 0), primary, font=font_p)
        s_bb = draw.textbbox((0, 0), secondary, font=font_s)
        p_h = p_bb[3] - p_bb[1]
        s_h = s_bb[3] - s_bb[1]
        text_block_h = p_h + s_h
        text_y = y + (row_h - text_block_h) // 2
        draw.text((text_x, text_y), primary, fill=COLOR_BLACK, font=font_p)
        draw.text(
            (text_x, text_y + p_h),
            secondary,
            fill=COLOR_GRAY,
            font=font_s,
        )
    else:
        bbox = draw.textbbox((0, 0), primary, font=font_p)
        text_h = bbox[3] - bbox[1]
        draw.text(
            (text_x, y + (row_h - text_h) // 2),
            primary,
            fill=COLOR_BLACK,
            font=font_p,
        )

    # Right-aligned value
    if value:
        bbox = draw.textbbox((0, 0), value, font=font_s)
        vw = bbox[2] - bbox[0]
        vh = bbox[3] - bbox[1]
        draw.text(
            (x + w - m.padding - vw, y + (row_h - vh) // 2),
            value,
            fill=COLOR_GRAY,
            font=font_s,
        )


def _draw_chip(
    draw: ImageDraw.ImageDraw,
    img: Image.Image,
    x: int,
    y: int,
    h: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    border: int,
    *,
    icon: tuple[Image.Image, Image.Image] | None = None,
    inverted: bool = False,
) -> int:
    """Draw a pill-shaped chip and return the x coordinate after it.

    Renders a rounded-rectangle container whose end-caps are perfect
    semicircles (``radius = h // 2``).  The chip width is computed from
    the text measurement plus horizontal padding and, when present, an
    icon.  All internal dimensions are proportional to ``h``.

    Args:
        draw: PIL ImageDraw context for shapes and text.
        img: PIL Image for pasting icon PNGs via ``img.paste()``.
        x: Left edge of the chip in pixels.
        y: Top edge of the chip in pixels.
        h: Chip height in pixels (also controls all internal sizing).
        text: Label text drawn inside the chip.
        font: Font used for ``text`` measurement and rendering.
        border: Outline stroke width in pixels.
        icon: ``(gray, mask)`` tuple from ``_load_icon()``, or
            ``None`` for a text-only chip.  Resized internally
            to ``round(h * 0.29)`` pixels; callers should load
            icons at a size at least this large to avoid
            upscaling artifacts.
        inverted: When ``True``, fill the chip black and draw text and
            icon in white (used for problem / urgent states).

    Returns:
        The x coordinate immediately to the right of the chip
        (``x + chip_w``), suitable for placing the next chip.
    """
    bbox = draw.textbbox((0, 0), text, font=font)
    # int() narrows the PIL stub type (int | float) to int so that
    # chip_w stays int and the return type matches.
    text_w = int(bbox[2] - bbox[0])
    pad_h = round(h * 0.18)
    icon_sz = round(h * 0.29)
    icon_gap = round(h * 0.14)
    chip_w = pad_h * 2 + text_w
    if icon is not None:
        chip_w += icon_sz + icon_gap
    radius = h // 2

    bg = COLOR_BLACK if inverted else COLOR_WHITE
    fg = COLOR_WHITE if inverted else COLOR_BLACK

    draw.rounded_rectangle(
        [x, y, x + chip_w, y + h],
        radius=radius,
        fill=bg,
        outline=COLOR_BLACK,
        width=border,
    )
    cx = x + pad_h
    if icon is not None:
        icon_y = y + (h - icon_sz) // 2
        gray, mask = icon
        resized_gray = gray.resize(
            (icon_sz, icon_sz), Image.Resampling.LANCZOS
        )
        resized_mask = mask.resize(
            (icon_sz, icon_sz), Image.Resampling.LANCZOS
        )
        if inverted:
            resized_gray = ImageOps.invert(resized_gray)
        img.paste(resized_gray, (cx, icon_y), resized_mask)
        cx += icon_sz + icon_gap
    # Vertically center the text glyph within the chip using the
    # measured bounding box height (not the nominal font size, which
    # includes ascender/descender space that would shift the glyph
    # upward).
    text_h = bbox[3] - bbox[1]
    text_y = y + (h - text_h) // 2
    draw.text((cx, text_y), text, fill=fg, font=font)
    return x + chip_w


def _draw_chip_flow(
    draw: ImageDraw.ImageDraw,
    img: Image.Image,
    x: int,
    y: int,
    w: int,
    h: int,
    chips: list[dict[str, Any]],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    border: int,
) -> int:
    """Lay out chips in a horizontal flow with wrapping.

    Draws each chip from ``chips`` left-to-right.  When a chip would
    extend past ``x + w``, it wraps to the next line.  The first chip
    on a new line is never skipped — a chip wider than ``w`` is drawn
    at the left edge and will overflow.

    Args:
        draw: PIL ImageDraw context for shapes and text.
        img: PIL Image for icon pasting (forwarded to ``_draw_chip``).
        x: Left edge of the flow container.
        y: Top edge of the flow container.
        w: Maximum width of the flow container in pixels.
        h: Height of each chip row in pixels.
        chips: Sequence of chip descriptors.  Each dict may contain:
            ``text`` (str, required), ``icon`` (``(gray, mask)`` tuple,
            optional), ``inverted`` (bool, optional, default False).
        font: Font used for text measurement and rendering.
        border: Outline stroke width forwarded to ``_draw_chip``.

    Returns:
        The y coordinate at the bottom of the last chip row
        (``last_row_y + h``).
    """
    if not chips:
        return y
    # Chip-to-chip gap — same ratio as icon_sz by coincidence.
    gap = round(h * 0.29)
    cur_x = x
    cur_y = y
    for chip in chips:
        # Measure chip width for wrapping — must stay in sync
        # with _draw_chip()'s chip_w calculation.
        bbox = draw.textbbox((0, 0), chip["text"], font=font)
        text_w = bbox[2] - bbox[0]
        pad_h = round(h * 0.18)
        has_icon = chip.get("icon") is not None
        icon_sz = round(h * 0.29) if has_icon else 0
        icon_gap = round(h * 0.14) if has_icon else 0
        chip_w = pad_h * 2 + text_w + icon_sz + icon_gap

        # Wrap when the chip would overflow AND this is not the
        # first chip on the current line.  Note: cur_x includes
        # the trailing gap from the previous chip, so wrapping
        # is slightly eager (by one gap width).
        if cur_x + chip_w > x + w and cur_x > x:
            cur_x = x
            cur_y += h + gap
        cur_x = _draw_chip(
            draw,
            img,
            cur_x,
            cur_y,
            h,
            chip["text"],
            font,
            border,
            icon=chip.get("icon"),
            inverted=chip.get("inverted", False),
        )
        cur_x += gap
    return cur_y + h


def _compute_right_edge(x: int, widget: Widget, config_width: int) -> int:
    """Return the right boundary for content layout.

    Uses the widget's explicit width override if set, otherwise
    falls back to the full display width.

    Args:
        x: Left x-coordinate of the widget.
        widget: Widget configuration dict.
        config_width: Display width from the config.

    Returns:
        Right-edge x-coordinate.
    """
    w = widget.get("w")
    return (x + w) if w is not None else config_width


class _MultiEntityParams(NamedTuple):
    """Common fields shared by multi-entity widget renderers."""

    x: int
    y: int
    font_size: int
    title: str
    entity_ids: list[str]
    states: dict[str, Any]
    right_edge: int


def _extract_multi_entity_params(
    widget: Widget,
    config: DisplayConfig,
    default_font_size: int,
) -> _MultiEntityParams:
    """Extract common fields shared by multi-entity renderers.

    Args:
        widget: Widget configuration dict.
        config: Display configuration dict.
        default_font_size: Default font size for this widget type.

    Returns:
        A _MultiEntityParams tuple with the extracted values.
    """
    x = widget.get("x", PADDING)
    y = widget.get("y", 0)
    font_size = widget.get("font_size", default_font_size)
    title = widget.get("title", "")
    entity_ids: list[str] = widget.get("entities", [])
    states = config.get("states", {})
    right_edge = _compute_right_edge(x, widget, config["width"])
    return _MultiEntityParams(
        x, y, font_size, title, entity_ids, states, right_edge
    )


def _draw_section_title(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    title: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    advance: float,
    scale: float,
) -> int:
    """Draw an optional section title and return the updated y.

    Args:
        draw: PIL ImageDraw context.
        x: Left x-coordinate for the title text.
        y: Current y-coordinate.
        title: Title string; when empty, y is returned unchanged.
        font: Font to render the title with.
        advance: Base vertical advance after the title (unscaled).
        scale: Scaling factor applied to the advance.

    Returns:
        Updated y-coordinate after the title (or unchanged if empty).
    """
    if not title:
        return y
    draw.text((x, y), title, fill=COLOR_BLACK, font=font)
    return y + round(advance * scale)


class _EntityInfo(NamedTuple):
    """Resolved entity state, attributes, and display label."""

    state: dict[str, Any]
    attrs: dict[str, Any]
    label: str


def _resolve_entity(
    entity_id: str,
    states: dict[str, Any],
    renderer_name: str,
) -> _EntityInfo | None:
    """Look up an entity and return its info, or None if missing.

    Args:
        entity_id: Home Assistant entity identifier.
        states: Mapping of entity IDs to state dicts.
        renderer_name: Name of the calling renderer (for debug logs).

    Returns:
        An _EntityInfo tuple, or None when the entity is absent.
    """
    state = states.get(entity_id)
    if state is None:
        _LOGGER.debug(
            "%s: entity %r not in states",
            renderer_name,
            entity_id,
        )
        return None
    attrs = state.get("attributes", {})
    label = attrs.get("friendly_name", entity_id)
    return _EntityInfo(state, attrs, label)


def _draw_indicator(
    draw: ImageDraw.ImageDraw,
    bbox: list[int | float],
    filled: bool,
    shape: str = "rectangle",
) -> None:
    """Draw a filled or outlined indicator shape.

    Args:
        draw: PIL ImageDraw context.
        bbox: Bounding box ``[x0, y0, x1, y1]`` for the shape.
        filled: When True, fill with black; otherwise outline in gray.
        shape: ``"rectangle"`` or ``"ellipse"``.
    """
    fn = draw.ellipse if shape == "ellipse" else draw.rectangle
    if filled:
        fn(bbox, fill=COLOR_BLACK)
    else:
        fn(bbox, outline=COLOR_GRAY)


def render_text(
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    config: DisplayConfig,
) -> None:
    """Draw a text widget with optional alignment and custom font size."""
    x = widget.get("x", PADDING)
    y = widget.get("y", 0)
    text = widget.get("text", "")
    font_size = widget.get("font_size", FONT_SIZE_TEXT)
    color = widget.get("color", COLOR_BLACK)
    align = widget.get("align", Align.LEFT)

    font = _load_font(font_size, font=widget.get("font", "roboto"))
    emoji_font = _emoji_font_for(widget, font_size)
    right_edge = _compute_right_edge(x, widget, config["width"])

    if align in (Align.RIGHT, Align.CENTER):
        text_w = _rich_text_width(draw, text, font, emoji_font)
        if align == Align.RIGHT:
            x = round(right_edge - PADDING - text_w)
        else:
            x = round(x + (right_edge - x - text_w) / 2)

    _draw_rich_text(draw, (x, y), text, font, emoji_font, color)


def render_text_multiline(
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    config: DisplayConfig,
) -> None:
    """Draw a word-wrapped text widget, breaking at word boundaries."""
    x = widget.get("x", PADDING)
    y = widget.get("y", 0)
    text = str(widget.get("text", ""))
    font_size = widget.get("font_size", FONT_SIZE_TEXT)
    color = widget.get("color", COLOR_BLACK)
    right_edge = _compute_right_edge(x, widget, config["width"])
    max_width = right_edge - x
    line_height = int(widget.get("line_height", font_size + 6))

    font = _load_font(font_size, font=widget.get("font", "roboto"))
    emoji_font = _emoji_font_for(widget, font_size)

    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = (current + " " + word).strip()
        if _rich_text_width(draw, candidate, font, emoji_font) <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)

    cur_y = y
    for line in lines:
        _draw_rich_text(draw, (x, cur_y), line, font, emoji_font, color)
        cur_y += line_height


def render_line(
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    _config: DisplayConfig,
) -> None:
    """Draw a straight line between two points defined by the widget."""
    x = widget.get("x", PADDING)
    y = widget.get("y", 0)
    x2 = widget.get("x2", x)
    y2 = widget.get("y2", y)
    color = widget.get("color", COLOR_LIGHT_GRAY)
    width = widget.get("width", 1)
    draw.line([(x, y), (x2, y2)], fill=color, width=width)


def render_separator(
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    config: DisplayConfig,
) -> None:
    """Draw a full-width horizontal rule at the given y position."""
    y = widget.get("y", 0)
    color = widget.get("color", COLOR_LIGHT_GRAY)
    x0 = widget.get("x", PADDING)
    w_override = widget.get("w")
    x1 = (
        x0 + w_override
        if w_override is not None
        else config["width"] - PADDING
    )
    draw.line([(x0, y), (x1, y)], fill=color, width=1)


_DAY_ABBREV = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _draw_weather_icon(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    size: int,
    condition: str,
) -> None:
    """Paste a weather condition icon centred at (cx, cy), or draw '?'."""
    result = _load_icon(condition, size)
    if result is not None:
        gray, mask = result
        img.paste(gray, (cx - size // 2, cy - size // 2), mask)
    else:
        font = _load_font(size)
        bbox = draw.textbbox((0, 0), "?", font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(
            (cx - tw // 2, cy - th // 2),
            "?",
            fill=COLOR_BLACK,
            font=font,
        )


def _draw_detail_chip(
    img: Image.Image | None,
    draw: ImageDraw.ImageDraw,
    x: int,
    text_y: int,
    icon_name: str,
    text: str,
    icon_size: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> int:
    """Draw an icon-plus-text chip and return the x coordinate after it."""
    bbox = draw.textbbox((0, 0), text, font=font)
    text_h = bbox[3] - bbox[1]
    icon_y = int(text_y + (text_h - icon_size) // 2)
    if img is not None:
        result = _load_icon(icon_name, icon_size)
        if result is not None:
            gray, mask = result
            img.paste(gray, (x, icon_y), mask)
    text_x = x + icon_size + round(icon_size * 0.25)
    draw.text((text_x, text_y), text, fill=COLOR_BLACK, font=font)
    text_w = int(bbox[2] - bbox[0])
    return text_x + text_w


# How dark the supporting text in the forecast is drawn. On a four-level panel
# there is nothing meaningful between these three: everything above roughly 87
# lands on one flat tone, below that the dithering starts mixing black in, and
# then there is only black itself. Hence three steps and not a free number.
# Each step is (supporting text, divider line).
FORECAST_CONTRAST = {
    "normal": (COLOR_GRAY, COLOR_LIGHT_GRAY),
    "high": (COLOR_DARK_GRAY, COLOR_GRAY),
    "max": (COLOR_BLACK, COLOR_GRAY),
}
DEFAULT_FORECAST_CONTRAST = "high"


def _forecast_tones(widget: Widget) -> tuple[int, int]:
    """Return the (text, divider) tones for the widget's contrast setting.

    "normal" is what this widget always did and still suits a panel with 16
    grey levels. A four-level panel such as the TRMNL needs "high" to keep the
    day names and the low temperatures readable, which is why that is the
    default; "max" drops the distinction with the high temperature entirely.
    """
    keuze = widget.get("contrast", DEFAULT_FORECAST_CONTRAST)
    if keuze not in FORECAST_CONTRAST:
        _LOGGER.debug(
            "render_weather: unknown contrast %r, falling back to %r",
            keuze,
            DEFAULT_FORECAST_CONTRAST,
        )
        keuze = DEFAULT_FORECAST_CONTRAST
    return FORECAST_CONTRAST[keuze]


def render_weather(
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    config: DisplayConfig,
) -> None:
    """Draw current conditions, detail chips, and a multi-day forecast."""
    entity_id = widget.get("entity", "")
    state = config.get("states", {}).get(entity_id)
    if state is None:
        _LOGGER.warning(
            "render_weather: entity %r not in states, widget will be blank",
            entity_id,
        )
        return

    x = widget.get("x", PADDING)
    y = widget.get("y", 0)
    font_size = widget.get("font_size", FONT_SIZE_WEATHER)
    forecast_days = widget.get("forecast_days", 5)
    width = config["width"]
    right_edge = _compute_right_edge(x, widget, width)

    s = font_size / FONT_SIZE_WEATHER
    font_xl = _load_font(round(48 * s))
    font_sm = _load_font(round(16 * s))
    font_xs = _load_font(round(14 * s))

    condition = state.get("state", "")
    attrs = state.get("attributes", {})
    temp = attrs.get("temperature", "--")
    temp_unit = attrs.get("temperature_unit", "°C")
    humidity = attrs.get("humidity")
    wind = attrs.get("wind_speed")
    wind_unit = attrs.get("wind_speed_unit", "km/h")
    pressure = attrs.get("pressure")
    pressure_unit = attrs.get("pressure_unit", "hPa")
    cloud_coverage = attrs.get("cloud_coverage")

    img = config.get("_image")

    # Row 1: condition icon + temperature
    icon_size = round(64 * s)
    icon_cx = x + icon_size // 2
    icon_cy = y + icon_size // 2
    if img is not None:
        _draw_weather_icon(img, draw, icon_cx, icon_cy, icon_size, condition)

    temp_text = f"{_fmt_temp(temp)}{temp_unit}"
    temp_bbox = draw.textbbox((0, 0), temp_text, font=font_xl)
    temp_h = temp_bbox[3] - temp_bbox[1]
    temp_y = y + (icon_size - temp_h) // 2
    draw.text(
        (x + icon_size + round(12 * s), temp_y),
        temp_text,
        fill=COLOR_BLACK,
        font=font_xl,
    )

    # Row 2: detail chips with small icons
    detail_y = y + icon_size + round(8 * s)
    detail_icon_size = round(18 * s)
    chip_x = x
    chip_gap = round(20 * s)

    if humidity is not None:
        chip_x = _draw_detail_chip(
            img,
            draw,
            chip_x,
            detail_y,
            "humidity",
            f"{humidity}%",
            detail_icon_size,
            font_sm,
        )
        chip_x += chip_gap
    if pressure is not None:
        chip_x = _draw_detail_chip(
            img,
            draw,
            chip_x,
            detail_y,
            "barometer",
            f"{pressure}{pressure_unit}",
            detail_icon_size,
            font_sm,
        )
        chip_x += chip_gap
    if wind is not None:
        chip_x = _draw_detail_chip(
            img,
            draw,
            chip_x,
            detail_y,
            "wind",
            f"{wind}{wind_unit}",
            detail_icon_size,
            font_sm,
        )
        chip_x += chip_gap
    if cloud_coverage is not None:
        _draw_detail_chip(
            img,
            draw,
            chip_x,
            detail_y,
            "cloud",
            f"{cloud_coverage}%",
            detail_icon_size,
            font_sm,
        )

    # Forecast
    forecast = attrs.get("forecast", [])
    if not forecast or forecast_days <= 0:
        return

    muted, divider = _forecast_tones(widget)

    separator_y = detail_y + round(22 * s)
    draw.line(
        [(x, separator_y), (right_edge - PADDING, separator_y)],
        fill=divider,
        width=1,
    )

    forecast_y = separator_y + round(6 * s)
    col_width = (right_edge - x - PADDING) // forecast_days

    for i, day in enumerate(forecast[:forecast_days]):
        cx = x + col_width * i + col_width // 2

        # Day label
        dt_str = day.get("datetime")
        if dt_str:
            dt = datetime.fromisoformat(dt_str)
            day_label = _DAY_ABBREV[dt.weekday()]
        else:
            day_label = ""
        bbox = draw.textbbox((0, 0), day_label, font=font_sm)
        text_w = bbox[2] - bbox[0]
        draw.text(
            (cx - text_w // 2, forecast_y),
            day_label,
            fill=muted,
            font=font_sm,
        )

        # Condition icon
        if img is not None:
            _draw_weather_icon(
                img,
                draw,
                cx,
                forecast_y + round(34 * s),
                round(28 * s),
                day.get("condition", ""),
            )

        # High temp
        hi = day.get("temperature", "")
        hi_text = f"{_fmt_temp(hi)}°" if hi != "" else ""
        bbox = draw.textbbox((0, 0), hi_text, font=font_sm)
        text_w = bbox[2] - bbox[0]
        draw.text(
            (cx - text_w // 2, forecast_y + round(52 * s)),
            hi_text,
            fill=COLOR_BLACK,
            font=font_sm,
        )

        # Low temp
        lo = day.get("templow", "")
        lo_text = f"{_fmt_temp(lo)}°" if lo != "" else ""
        bbox = draw.textbbox((0, 0), lo_text, font=font_sm)
        text_w = bbox[2] - bbox[0]
        draw.text(
            (cx - text_w // 2, forecast_y + round(70 * s)),
            lo_text,
            fill=muted,
            font=font_sm,
        )

        # Precipitation
        precip = day.get("precipitation")
        if precip is not None and precip > 0:
            precip_unit = attrs.get("precipitation_unit", "mm")
            precip_text = f"{precip}{precip_unit}"
            bbox = draw.textbbox((0, 0), precip_text, font=font_xs)
            text_w = bbox[2] - bbox[0]
            draw.text(
                (cx - text_w // 2, forecast_y + round(88 * s)),
                precip_text,
                fill=muted,
                font=font_xs,
            )


_SENSOR_ROW_HEIGHT = 30
_SENSOR_TITLE_ADVANCE = 32


def render_sensor_rows(
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    config: DisplayConfig,
) -> None:
    """Draw a labelled list of sensor values with right-aligned readings."""
    (x, y, font_size, title, entity_ids, states, right_edge) = (
        _extract_multi_entity_params(widget, config, FONT_SIZE_SENSOR_ROWS)
    )

    s = font_size / FONT_SIZE_SENSOR_ROWS
    font_md = _load_font(font_size)
    row_height = round(_SENSOR_ROW_HEIGHT * s)

    y = _draw_section_title(
        draw, x, y, title, font_md, _SENSOR_TITLE_ADVANCE, s
    )

    for entity_id in entity_ids:
        info = _resolve_entity(entity_id, states, "render_sensor_rows")
        if info is None:
            continue
        value = info.state.get("state", "")
        unit = info.attrs.get("unit_of_measurement", "")
        display_val = f"{value}{unit}" if unit else value

        draw.text(
            (x + round(16 * s), y),
            info.label,
            fill=COLOR_BLACK,
            font=font_md,
        )
        bbox = draw.textbbox((0, 0), display_val, font=font_md)
        text_w = bbox[2] - bbox[0]
        draw.text(
            (right_edge - PADDING - text_w, y),
            display_val,
            fill=COLOR_BLACK,
            font=font_md,
        )
        y += row_height


_BATTERY_BODY_W = 22
_BATTERY_BODY_H = 10
_BATTERY_NUB_W = 2
_BATTERY_NUB_H = 4


def render_device_battery(
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    config: DisplayConfig,
) -> None:
    """Draw battery icon and percentage for the device's own battery.

    The level normally comes from the integration's own battery sensor, which
    is filled when a device reports its battery while fetching the image. A
    device that never talks to Home Assistant directly, such as a TRMNL behind
    its own BYOS server, leaves that empty even though Home Assistant does know
    the level from somewhere else. For that case the widget takes an optional
    ``entity`` field and reads the percentage from that entity instead.
    """
    entity_id = widget.get("entity")
    if entity_id:
        info = _resolve_entity(
            entity_id,
            config.get("states", {}),
            "render_device_battery",
        )
        level = info.state.get("state") if info is not None else None
    else:
        level = config.get("device_battery_level")

    # An entity can be "unknown" or "unavailable", and a percentage from a
    # template may arrive as "66.0", so parse defensively instead of int().
    try:
        pct = max(0, min(100, round(float(str(level)))))
    except (TypeError, ValueError):
        _LOGGER.debug(
            "render_device_battery: no usable battery level (%r), skipping",
            level,
        )
        return

    x = widget.get("x", PADDING)
    y = widget.get("y", 0)
    font_size = widget.get("font_size", FONT_SIZE_DEVICE_BATTERY)
    color = widget.get("color", COLOR_BLACK)

    s = font_size / FONT_SIZE_DEVICE_BATTERY
    bw = round(_BATTERY_BODY_W * s)
    bh = round(_BATTERY_BODY_H * s)
    nub_w = round(_BATTERY_NUB_W * s)
    nub_h = round(_BATTERY_NUB_H * s)
    nub_gap = max(1, round(s))
    gap = round(4 * s)

    font = _load_font(font_size, font=widget.get("font", "roboto"))
    label = f"{pct}%"
    bbox = draw.textbbox((0, 0), label, font=font)
    text_h = bbox[3] - bbox[1]
    icon_y = y + bbox[1] + (text_h - bh) // 2

    draw.rectangle(
        [x, icon_y, x + bw, icon_y + bh],
        outline=COLOR_GRAY,
        width=1,
    )

    nub_y = icon_y + (bh - nub_h) // 2
    draw.rectangle(
        [x + bw + nub_gap, nub_y, x + bw + nub_gap + nub_w - 1, nub_y + nub_h],
        fill=COLOR_GRAY,
    )

    fill_w = int((bw - 2) * pct / 100)
    if fill_w > 0:
        draw.rectangle(
            [x + 1, icon_y + 1, x + 1 + fill_w, icon_y + bh - 1],
            fill=color,
        )

    draw.text(
        (x + bw + nub_gap + nub_w + gap, y),
        label,
        fill=color,
        font=font,
    )


_STATUS_ICON_SIZE = 12
_STATUS_ROW_HEIGHT = 26
_STATUS_TITLE_ADVANCE = 30
_PROBLEM_DEVICE_CLASSES = {
    "door",
    "window",
    "garage_door",
    "opening",
    "moisture",
    "smoke",
    "gas",
    "problem",
    "safety",
    "tamper",
    "vibration",
}


def render_status_icons(
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    config: DisplayConfig,
) -> None:
    """Draw binary-sensor status icons, highlighting problem states."""
    (x, y, font_size, title, entity_ids, states, right_edge) = (
        _extract_multi_entity_params(widget, config, FONT_SIZE_STATUS_ICONS)
    )

    s = font_size / FONT_SIZE_STATUS_ICONS
    _font_name = widget.get("font", "roboto")
    font = _load_font(font_size, font=_font_name)
    font_title = _load_font(round(22 * s), font=_font_name)
    sz = round(_STATUS_ICON_SIZE * s)
    row_height = round(_STATUS_ROW_HEIGHT * s)

    y = _draw_section_title(
        draw, x, y, title, font_title, _STATUS_TITLE_ADVANCE, s
    )

    cur_x = x
    for entity_id in entity_ids:
        info = _resolve_entity(entity_id, states, "render_status_icons")
        if info is None:
            continue
        label = info.label
        is_on = info.state.get("state") == "on"
        device_class = info.attrs.get("device_class", "")
        is_problem = is_on and device_class in _PROBLEM_DEVICE_CLASSES

        bbox = draw.textbbox((0, 0), label, font=font)
        text_w = bbox[2] - bbox[0]
        item_w = sz + round(6 * s) + text_w + round(20 * s)

        if cur_x + item_w > right_edge - PADDING and cur_x > x:
            cur_x = x
            y += row_height

        icon_top = y + round(4 * s)
        _draw_indicator(
            draw,
            [cur_x, icon_top, cur_x + sz, icon_top + sz],
            is_problem,
        )

        draw.text(
            (cur_x + sz + round(6 * s), y), label, fill=COLOR_BLACK, font=font
        )

        cur_x += item_w


_WASTE_ROW_HEIGHT = 28
_WASTE_TITLE_ADVANCE = 32
_WASTE_ICON_SIZE = 10


def _parse_days_until(raw: str, today: date) -> int | None:
    """Parse an ISO date or integer offset into days from today."""
    try:
        target = date.fromisoformat(raw)
        return (target - today).days
    except ValueError:
        pass
    try:
        return int(raw)
    except (ValueError, TypeError):
        return None


def _format_relative_date(days: int | None, raw: str) -> str:
    """Return 'today', 'tomorrow', 'in N days', or the original string."""
    if days is None or days < 0:
        return raw
    if days == 0:
        return "today"
    if days == 1:
        return "tomorrow"
    return f"in {days} days"


def render_waste_schedule(
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    config: DisplayConfig,
) -> None:
    """Draw upcoming waste-collection entries due within the next 3 days."""
    (x, y, font_size, title, entity_ids, states, right_edge) = (
        _extract_multi_entity_params(widget, config, FONT_SIZE_WASTE_SCHEDULE)
    )

    s = font_size / FONT_SIZE_WASTE_SCHEDULE
    font_md = _load_font(round(22 * s))
    font_sm = _load_font(font_size)
    sz = round(_WASTE_ICON_SIZE * s)
    row_height = round(_WASTE_ROW_HEIGHT * s)

    y = _draw_section_title(
        draw, x, y, title, font_md, _WASTE_TITLE_ADVANCE, s
    )

    today = date.today()
    for entity_id in entity_ids:
        info = _resolve_entity(entity_id, states, "render_waste_schedule")
        if info is None:
            continue
        label = info.label
        raw = info.state.get("state", "")

        days = _parse_days_until(raw, today)
        if days is not None and (days < 0 or days > 3):
            continue
        icon_top = y + round(6 * s)
        _draw_indicator(
            draw,
            [x, icon_top, x + sz, icon_top + sz],
            days is not None and days <= 1,
            shape="ellipse",
        )

        draw.text(
            (x + sz + round(8 * s), y),
            label,
            fill=COLOR_BLACK,
            font=font_sm,
        )

        date_str = _format_relative_date(days, raw)
        bbox = draw.textbbox((0, 0), date_str, font=font_sm)
        text_w = bbox[2] - bbox[0]
        draw.text(
            (right_edge - PADDING - text_w, y),
            date_str,
            fill=COLOR_GRAY,
            font=font_sm,
        )
        y += row_height


def _draw_polyline_dashed(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[int, int]],
    color: int,
    width: int,
    dash: tuple[int, ...] | None,
) -> None:
    """Draw a polyline with an optional dash pattern."""
    if len(points) < 2:
        return
    if dash is None:
        draw.line(points, fill=color, width=width)
        return
    on_px, off_px = dash
    drawing = True
    remaining = float(on_px)
    for i in range(len(points) - 1):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        dx, dy = x2 - x1, y2 - y1
        seg = (dx * dx + dy * dy) ** 0.5
        if seg < 0.1:
            continue
        pos = 0.0
        while pos < seg:
            step = min(remaining, seg - pos)
            if drawing:
                t0, t1 = pos / seg, (pos + step) / seg
                draw.line(
                    [
                        (round(x1 + dx * t0), round(y1 + dy * t0)),
                        (round(x1 + dx * t1), round(y1 + dy * t1)),
                    ],
                    fill=color,
                    width=width,
                )
            pos += step
            remaining -= step
            if remaining <= 0.0:
                drawing = not drawing
                remaining = float(on_px if drawing else off_px)


# (line_width, dash_pattern)
_SERIES_STYLES: list[tuple[int, tuple[int, ...] | None]] = [
    (2, None),  # solid
    (2, (10, 5)),  # dashed
    (1, (3, 4)),  # dotted
    (2, (14, 4, 3, 4)),  # dash-dot — falls back to long-dash
    (1, None),  # thin solid
]


def _hex_to_gray_float(hex_color: str) -> float:
    """Convert a hex color string to a matplotlib grayscale float."""
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 3:
        hex_color = "".join(c * 2 for c in hex_color)
    try:
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    except (ValueError, IndexError):
        return 0.0


def hourly_usage(
    points: list[dict[str, float]],
    day_start: float,
    now: float,
    factor: float = 1.0,
) -> list[float | None]:
    """Usage per hour of today for an ever-increasing meter.

    ``points`` are the raw states (``t`` timestamp, ``v`` value) of a
    meter such as a water, gas or electricity counter, starting with the
    state at or before ``day_start`` (local midnight). Each increase is
    booked in the hour it was reported. A drop (a meter that restarted
    and fell back) is skipped, like the utility_meter helper does, and
    counting goes on from the lower value.

    Returns 24 values, one per hour since midnight. Hours that have not
    started yet are ``None`` so the chart can leave them empty. ``factor``
    converts units, for example 1000 for m3 to litres.
    """
    usage: list[float | None] = [None] * 24
    current_hour = min(23, max(0, int((now - day_start) // 3600)))
    for hour in range(current_hour + 1):
        usage[hour] = 0.0

    previous: float | None = None
    for point in sorted(points, key=lambda p: p.get("t", 0.0)):
        t, v = point.get("t"), point.get("v")
        if t is None or v is None:
            continue
        if previous is not None and t > day_start:
            delta = v - previous
            hour = int((t - day_start) // 3600)
            if delta > 0 and 0 <= hour <= current_hour:
                usage[hour] = (usage[hour] or 0.0) + delta * factor
        previous = v
    return usage


def _nice_axis_max(value: float, max_ticks: int = 5) -> tuple[float, float]:
    """Round ``value`` up to a tidy axis maximum. Returns (max, step)."""
    if value <= 0:
        return 1.0, 0.5
    rough_step = value / max_ticks
    magnitude = 10 ** math.floor(math.log10(rough_step))
    step = magnitude
    for factor in (1, 2, 5, 10):
        step = magnitude * factor
        if step >= rough_step:
            break
    return math.ceil(value / step) * step, step


def _render_hourly_usage(  # noqa: C901
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    config: DisplayConfig,
) -> None:
    """Bar chart with one bar per hour of today: how much was used in
    that hour (a histogram, not a running total).
    """
    x = widget.get("x", PADDING)
    y = widget.get("y", 0)
    w = widget.get("w") or config["width"] - x - PADDING
    h = widget.get("h", 200)

    series = widget.get("config", {}).get("series", [])
    entities = [s.get("entity") for s in series if s.get("entity")]
    entities += [e for e in widget.get("entities", []) if e]
    if not entities:
        return
    day_start = config.get("day_start")
    now = config.get("now")
    if day_start is None or now is None:
        return

    usage = hourly_usage(
        config.get("histories", {}).get(entities[0], []),
        day_start,
        now,
        float(widget.get("value_factor", 1) or 1),
    )

    font_sm = _load_font(max(8, round(h * 0.08)))
    font_title = _load_font(widget.get("title_font_size", 18))
    title = widget.get("title", "")

    top = y + 2
    if title:
        draw.text((x, top), title, fill=COLOR_BLACK, font=font_title)
        top += draw.textbbox((0, 0), "Ag", font=font_title)[3] + 8

    tick_h = draw.textbbox((0, 0), "0", font=font_sm)[3]
    px1, px2 = x + 44, x + w - 6
    py1, py2 = top + tick_h // 2, y + h - tick_h - 8
    plot_w, plot_h = px2 - px1, py2 - py1
    if plot_w < 48 or plot_h < 20:
        return

    highest = max((u for u in usage if u is not None), default=0.0)
    if widget.get("y_max") is not None:
        axis_max, step = float(widget["y_max"]), float(widget["y_max"]) / 4
    else:
        axis_max, step = _nice_axis_max(highest)

    def _vy(value: float) -> int:
        return round(py2 - min(value, axis_max) / axis_max * plot_h)

    # Horizontal grid lines with their value on the left.
    decimals = 0 if step >= 1 else max(0, -math.floor(math.log10(step)))
    tick = 0.0
    while tick <= axis_max + step * 0.001:
        ty = _vy(tick)
        if tick > 0:
            draw.line([(px1, ty), (px2, ty)], fill=COLOR_LIGHT_GRAY, width=1)
        label = f"{tick:.{decimals}f}"
        lw = draw.textbbox((0, 0), label, font=font_sm)[2]
        draw.text(
            (px1 - 6 - lw, ty - tick_h // 2),
            label,
            fill=COLOR_BLACK,
            font=font_sm,
        )
        tick += step

    # One slot per hour; the bar keeps a small gap on both sides.
    slot = plot_w / 24
    gap = max(1, round(slot * 0.15))
    for hour, value in enumerate(usage):
        if not value or value <= 0:
            continue
        bx1 = round(px1 + hour * slot) + gap
        bx2 = round(px1 + (hour + 1) * slot) - gap
        by1 = min(_vy(value), py2 - 1)
        draw.rectangle([bx1, by1, max(bx1, bx2), py2], fill=COLOR_BLACK)

    draw.line([(px1, py2), (px2, py2)], fill=COLOR_BLACK, width=2)

    # Hour labels: every 6 hours on a narrow chart, every 3 on a wide one.
    every = 3 if plot_w >= 600 else 6
    for hour in range(0, 25, every):
        tx = round(px1 + hour * slot)
        draw.line([(tx, py2), (tx, py2 + 3)], fill=COLOR_BLACK, width=1)
        label = f"{hour:02d}"
        lw = draw.textbbox((0, 0), label, font=font_sm)[2]
        lx = min(max(tx - lw // 2, x), x + w - lw)
        draw.text((lx, py2 + 5), label, fill=COLOR_BLACK, font=font_sm)


def render_chart(  # noqa: C901
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    config: DisplayConfig,
) -> None:
    """Render an ApexCharts-compatible time-series chart using pure PIL."""
    if widget.get("chart_type") == "hourly_usage":
        _render_hourly_usage(draw, widget, config)
        return

    x = widget.get("x", PADDING)
    y = widget.get("y", 0)
    w_raw = widget.get("w")
    w = w_raw if w_raw else config["width"] - x - PADDING
    h = widget.get("h", 200)

    chart_config = widget.get("config", {})
    series_configs = chart_config.get("series", [])
    yaxis_configs = chart_config.get("yaxis", [])
    histories = config.get("histories", {})

    yaxis_map = {ya.get("id", ""): ya for ya in yaxis_configs}

    series_entities = {s.get("entity") for s in series_configs}
    extra_series = [
        {"entity": eid, "yaxis_id": "", "stroke_width": 2, "color": "#000000"}
        for eid in widget.get("entities", [])
        if eid and eid not in series_entities
    ]
    series_configs = series_configs + extra_series

    visible = []
    for s in series_configs:
        show = s.get("show", {})
        if isinstance(show, dict) and not show.get("in_chart", True):
            continue
        if s.get("opacity", 1) == 0 or s.get("stroke_width", 1) == 0:
            continue
        visible.append(s)

    if not visible:
        return

    right_ids = {
        s.get("yaxis_id", "")
        for s in visible
        if yaxis_map.get(s.get("yaxis_id", ""), {}).get("opposite", False)
    }

    has_right = bool(right_ids)
    font_sm = _load_font(max(8, round(h * 0.08)))
    title = widget.get("title", "")
    ylabel = widget.get("ylabel", "")
    xlabel = widget.get("xlabel", "")

    font_label = _load_font(widget.get("label_font_size", 18))
    font_title = _load_font(widget.get("title_font_size", 18))

    _tmp_draw = ImageDraw.Draw(Image.new("L", (1, 1)))
    _lbb = _tmp_draw.textbbox((0, 0), "Ag", font=font_label)
    label_font_h = _lbb[3] + 6
    _tbb = _tmp_draw.textbbox((0, 0), "Ag", font=font_title)
    title_font_h = _tbb[3] + 6
    legend = widget.get("legend", "none")
    show_legend = legend != "none"
    legend_position = legend

    _smbb = _tmp_draw.textbbox((0, 0), "Ag", font=font_sm)
    legend_row_h = _smbb[3] + 4
    legend_rows = max(
        1, math.ceil(len(visible) / max(1, (config["width"] // 120)))
    )
    legend_h = (legend_row_h * legend_rows + 4) if show_legend else 0

    title_h = (title_font_h + 2 if title else 0) + (
        legend_h if legend_position == "top" else 0
    )
    left_margin = 44 + (label_font_h if ylabel else 0)
    right_margin = 40 if has_right else 6
    bottom_margin = (
        20
        + (label_font_h if xlabel else 0)
        + (legend_h if legend_position == "bottom" and show_legend else 0)
    )

    px1 = x + left_margin
    py1 = y + 4 + title_h
    px2 = x + w - right_margin
    py2 = y + h - bottom_margin
    plot_w = px2 - px1
    plot_h = py2 - py1

    if plot_w < 20 or plot_h < 20:
        return

    draw.rectangle([px1, py1, px2, py2], outline=COLOR_LIGHT_GRAY, width=1)

    # Titel + legenda bovenaan
    legend_y = y + 2
    if title:
        draw.text((px1, legend_y), title, fill=COLOR_BLACK, font=font_title)
        legend_y += title_font_h

    def _axis_scale(is_right: bool) -> tuple[float, float] | None:
        side = [
            s
            for s in visible
            if (s.get("yaxis_id", "") in right_ids) == is_right
        ]
        if not side:
            return None
        yid = side[0].get("yaxis_id", "")
        ya = yaxis_map.get(yid, {})
        s_min, s_max = ya.get("min"), ya.get("max")
        if s_min is not None and s_max is not None:
            return float(s_min), float(s_max)
        vals = [
            p["v"]
            for s in side
            for p in histories.get(s.get("entity", ""), [])
            if p.get("v") is not None
        ]
        if not vals:
            return 0.0, 1.0
        lo, hi = min(vals), max(vals)
        if lo == hi:
            lo, hi = lo - 1.0, hi + 1.0
        pad = (hi - lo) * 0.05
        return lo - pad, hi + pad

    left_scale = _axis_scale(False)
    right_scale = _axis_scale(True) if has_right else None

    # Widget-level y_min / y_max overrides for the left axis.
    y_min_override = widget.get("y_min")
    y_max_override = widget.get("y_max")
    has_override = y_min_override is not None or y_max_override is not None
    if left_scale is not None and has_override:
        lo, hi = left_scale
        if y_min_override is not None:
            lo = float(y_min_override)
        if y_max_override is not None:
            hi = float(y_max_override)
        left_scale = (lo, hi)

    all_times = [
        p["t"]
        for s in visible
        for p in histories.get(s.get("entity", ""), [])
        if p.get("t") is not None
    ]
    if not all_times:
        return
    t_start, t_end = min(all_times), max(all_times)
    if t_end == t_start:
        t_end = t_start + 1

    def _tx(t: float) -> int:
        return round(px1 + (t - t_start) / (t_end - t_start) * plot_w)

    def _vy(v: float, scale: tuple[float, float]) -> int:
        lo, hi = scale
        frac = (v - lo) / (hi - lo) if hi != lo else 0.0
        return round(py2 - frac * plot_h)

    def _nice_ticks(lo: float, hi: float, max_ticks: int = 6) -> list[float]:
        if hi <= lo:
            return [lo]
        span = hi - lo
        rough_step = span / (max_ticks - 1)
        magnitude = 10 ** math.floor(math.log10(rough_step))
        step = magnitude
        for factor in (1, 2, 5, 10):
            step = magnitude * factor
            if step >= rough_step:
                break
        start = math.ceil(lo / step) * step
        ticks: list[float] = []
        v = start
        while v <= hi + step * 0.001:
            ticks.append(round(v, 10))
            v += step
        return ticks

    def _draw_yaxis(scale: tuple[float, float], is_right: bool) -> None:
        lo, hi = scale
        ticks = _nice_ticks(lo, hi)
        prev_py: int | None = None
        for v in ticks:
            if v < lo - (hi - lo) * 0.01 or v > hi + (hi - lo) * 0.01:
                continue
            frac = (v - lo) / (hi - lo) if hi != lo else 0.0
            py = round(py2 - frac * plot_h)
            decimals = (
                0 if step >= 1 else max(0, -math.floor(math.log10(step)))
            )
            label = f"{v:.{decimals}f}"
            bbox = draw.textbbox((0, 0), label, font=font_sm)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if prev_py is not None and abs(py - prev_py) < th + 2:
                continue
            prev_py = py
            if not is_right:
                draw.line(
                    [(px1, py), (px2, py)], fill=COLOR_LIGHT_GRAY, width=1
                )
                draw.text(
                    (px1 - tw - 4, py - th // 2),
                    label,
                    fill=COLOR_GRAY,
                    font=font_sm,
                )
            else:
                draw.text(
                    (px2 + 4, py - th // 2),
                    label,
                    fill=COLOR_GRAY,
                    font=font_sm,
                )

    step = 1.0
    if left_scale is not None:
        ticks_left = _nice_ticks(left_scale[0], left_scale[1])
        if len(ticks_left) >= 2:
            step = ticks_left[1] - ticks_left[0]
        _draw_yaxis(left_scale, False)
    if right_scale is not None:
        _draw_yaxis(right_scale, True)

    span_hours = (t_end - t_start) / 3600.0
    for divisor in (1, 2, 3, 4, 6, 12, 24):
        if span_hours / divisor <= 6:
            hour_step = divisor
            break
    else:
        hour_step = 24

    import math as _math

    first_hour = _math.ceil(t_start / 3600) * 3600
    x_ticks = [
        first_hour + i * hour_step * 3600
        for i in range(int(span_hours / hour_step) + 2)
        if t_start <= first_hour + i * hour_step * 3600 <= t_end
    ]

    bbox_ex = draw.textbbox((0, 0), "00:00", font=font_sm)
    label_w = bbox_ex[2] - bbox_ex[0]
    prev_tx: int | None = None

    for ts in x_ticks:
        tx = round(px1 + (ts - t_start) / (t_end - t_start) * plot_w)
        if tx < px1 + label_w or tx > px2 - label_w:
            continue
        if prev_tx is not None and tx - prev_tx < label_w + 8:
            continue
        prev_tx = tx
        lbl = datetime.fromtimestamp(ts).strftime("%H:%M")
        bbox_l = draw.textbbox((0, 0), lbl, font=font_sm)
        lw = bbox_l[2] - bbox_l[0]
        draw.text((tx - lw // 2, py2 + 3), lbl, fill=COLOR_GRAY, font=font_sm)
        draw.line([(tx, py2), (tx, py2 + 3)], fill=COLOR_LIGHT_GRAY, width=1)

    # Legenda tekenen
    if show_legend:
        if legend_position == "bottom":
            leg_y = py2 + bottom_margin - legend_h + 2
        else:
            leg_y = legend_y
        leg_x = px1
        states = config.get("states", {})
        for idx, s in enumerate(visible):
            lw_style, dash_style = _SERIES_STYLES[idx % len(_SERIES_STYLES)][
                :2
            ]
            entity_id = s.get("entity", "")
            name = s.get("name") or states.get(entity_id, {}).get(
                "attributes", {}
            ).get("friendly_name", entity_id)
            bbox_n = draw.textbbox((0, 0), name, font=font_sm)
            item_w = 24 + 4 + (bbox_n[2] - bbox_n[0]) + 8
            if leg_x + item_w > px2 and leg_x > px1:
                leg_x = px1
                leg_y += (bbox_n[3] - bbox_n[1]) + 4
            mid_y = leg_y + (bbox_n[3] - bbox_n[1]) // 2
            _draw_polyline_dashed(
                draw,
                [(leg_x, mid_y), (leg_x + 24, mid_y)],
                COLOR_BLACK,
                lw_style,
                dash_style,
            )
            draw.text(
                (leg_x + 28, leg_y), name, fill=COLOR_BLACK, font=font_sm
            )
            leg_x += item_w

    for idx, s in enumerate(visible):
        entity_id = s.get("entity", "")
        is_right = s.get("yaxis_id", "") in right_ids
        scale = right_scale if is_right else left_scale
        if scale is None:
            continue
        data = [
            p for p in histories.get(entity_id, []) if p.get("v") is not None
        ]
        if len(data) < 2:
            continue
        lw_style, dash_style = _SERIES_STYLES[idx % len(_SERIES_STYLES)][:2]
        points_px = [
            (
                max(px1, min(px2, _tx(p["t"]))),
                max(py1, min(py2, _vy(p["v"], scale))),
            )
            for p in data
        ]
        _draw_polyline_dashed(
            draw, points_px, COLOR_BLACK, lw_style, dash_style
        )

    if xlabel:
        bbox = draw.textbbox((0, 0), xlabel, font=font_label)
        tw = bbox[2] - bbox[0]
        draw.text(
            (px1 + (plot_w - tw) // 2, py2 + round(bottom_margin * 0.45)),
            xlabel,
            fill=COLOR_BLACK,
            font=font_label,
        )

    if ylabel:
        img = config.get("_image")
        if img is not None:
            bbox = draw.textbbox((0, 0), ylabel, font=font_label)
            tw = bbox[2] - bbox[0]
            tmp = Image.new("L", (int(tw) + 4, int(bbox[3]) + 4), COLOR_WHITE)
            ImageDraw.Draw(tmp).text(
                (2, 2), ylabel, fill=COLOR_BLACK, font=font_label
            )
            rotated = tmp.rotate(90, expand=True)
            label_y = py1 + (plot_h - rotated.height) // 2
            img.paste(rotated, (x, label_y))


def _parse_event_start(raw: str) -> tuple[date, str] | None:
    """Split an event start into its date and a HH:MM string.

    All-day events arrive as a bare date and get an empty time.
    """
    if not raw:
        return None
    try:
        if len(raw) == 10:
            return date.fromisoformat(raw), ""
        moment = datetime.fromisoformat(raw)
    except ValueError:
        _LOGGER.debug("render_calendar: unparsable start %r", raw)
        return None
    return moment.date(), moment.strftime("%H:%M")


def _wall_clock(raw: str) -> datetime | None:
    """Turn an event start or end into local clock time, without a zone.

    Home Assistant hands out timed events in local time already, so dropping
    the offset keeps the hour you see in the calendar app. A bare date, as
    all-day events have, becomes midnight at the start of that day.
    """
    try:
        if len(raw) == 10:
            return datetime.combine(
                date.fromisoformat(raw), datetime.min.time()
            )
        return datetime.fromisoformat(raw).replace(tzinfo=None)
    except ValueError:
        return None


class _CalendarRow(NamedTuple):
    """One line of the calendar widget: an event as it shows on one day."""

    day: date
    time: str  # start time on the day the event starts, otherwise empty
    until: str  # end time on the last day of a long event, otherwise empty
    event: dict[str, Any]


def _calendar_rows(
    events: list[dict[str, Any]], first_day: date, last_day: date
) -> list[_CalendarRow]:
    """Turn events into rows, one for every day an event shows on.

    An event shows on:
    - the day it starts, with its start time (none for an all-day event);
    - every later day it fills from midnight to midnight, without a time, so
      a holiday is there on each day and not only on the first;
    - the day it ends, if it lasts longer than CALENDAR_LONG_EVENT and ends
      partway through that day, with the end time in `until`. A night shift
      from 22:00 to 08:00 is shorter, so it only shows on the evening it
      starts.

    Only days from first_day to last_day are kept. An event that started
    before today therefore shows under today, not under a date in the past.

    Within a day, rows without a time come first, then the rest by time.
    """
    rows: list[_CalendarRow] = []
    for event in events:
        begin_raw = str(event.get("start") or "")
        gesplitst = _parse_event_start(begin_raw)
        begin = _wall_clock(begin_raw)
        if gesplitst is None or begin is None:
            continue
        begin_dag, begin_tijd = gesplitst
        # Without a usable end, show the event on its first day only. An
        # all-day end is exclusive: an event on the 10th ends on the 11th.
        einde = _wall_clock(str(event.get("end") or "")) or begin
        lang = einde - begin > CALENDAR_LONG_EVENT

        dag = max(first_day, begin_dag)
        while dag <= last_day:
            middernacht = datetime.combine(dag, datetime.min.time())
            if dag == begin_dag:
                rows.append(_CalendarRow(dag, begin_tijd, "", event))
            elif einde >= middernacht + timedelta(days=1):
                rows.append(_CalendarRow(dag, "", "", event))
            elif lang and einde > middernacht:
                tot = einde.strftime("%H:%M")
                rows.append(_CalendarRow(dag, "", tot, event))
            else:
                break  # the event is over, no later day can show it
            dag += timedelta(days=1)

    # sort() keeps the order of equal keys, so rows without a time stay in
    # the order the events started.
    rows.sort(key=lambda r: (r.day, r.time != "", r.time))
    return rows


def _day_heading(
    day: date,
    today: date,
    day_names: list[str],
    month_names: list[str],
    today_label: str,
    tomorrow_label: str,
) -> str:
    """Return 'Today', 'Tomorrow' or 'Fri 11 Sep' for a day heading."""
    delta = (day - today).days
    if delta == 0:
        return today_label
    if delta == 1:
        return tomorrow_label
    return f"{day_names[day.weekday()]} {day.day} {month_names[day.month - 1]}"


def _fit_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    emoji_font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
) -> str:
    """Shorten text with an ellipsis until it fits within max_width."""
    if _rich_text_width(draw, text, font, emoji_font) <= max_width:
        return text
    kort = text
    while kort and (
        _rich_text_width(draw, kort + "\u2026", font, emoji_font) > max_width
    ):
        kort = kort[:-1]
    return (kort.rstrip() + "\u2026") if kort else ""


def _fit_text_with_suffix(
    draw: ImageDraw.ImageDraw,
    text: str,
    suffix: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    emoji_font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
) -> str:
    """Like _fit_text, but the suffix always stays whole.

    Used for " until 16:00" on the last day of a long event: when the line
    is too long, the summary gets shortened, never the end time.
    """
    if not suffix:
        return _fit_text(draw, text, font, max_width, emoji_font)
    ruimte = max_width - _rich_text_width(draw, suffix, font, emoji_font)
    return _fit_text(draw, text, font, int(ruimte), emoji_font) + suffix


def render_calendar(
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    config: DisplayConfig,
) -> None:
    """Draw upcoming calendar events, grouped under a heading per day.

    Events come from config["calendar_events"], already sorted by start and
    fetched through the calendar.get_events service. Set the entities field
    to show only some of the calendars that were fetched.

    An event spread over several days gets a row on each day, see
    _calendar_rows for which days and with which time.

    With show_calendar the calendar name is drawn before the summary, so a
    shift called "Avond" reads as "Bas Avond".
    """
    x = widget.get("x", PADDING)
    y = widget.get("y", 0)
    font_size = widget.get("font_size", FONT_SIZE_CALENDAR)
    title = widget.get("title", "")
    right_edge = _compute_right_edge(x, widget, config["width"])

    s = font_size / FONT_SIZE_CALENDAR
    font_row = _load_font(font_size, font=widget.get("font", "roboto"))
    font_day = _load_font(
        round(font_size * 0.8), font=widget.get("font", "roboto_medium")
    )
    font_title = _load_font(round(26 * s), font="roboto_medium")
    emoji_font = _emoji_font_for(widget, font_size)

    row_height = round(widget.get("row_height", font_size + 8))
    day_gap = round(font_size * 0.9)
    time_width = round(font_size * 2.9)

    y = _draw_section_title(draw, x, y, title, font_title, 34, s)

    events = config.get("calendar_events", []) or []
    wanted = widget.get("entities", [])
    if wanted:
        events = [e for e in events if e.get("entity_id") in wanted]

    max_events = widget.get("max_events", DEFAULT_CALENDAR_MAX_EVENTS)
    day_names = widget.get("day_names") or DEFAULT_DAY_NAMES
    month_names = widget.get("month_names") or DEFAULT_MONTH_NAMES
    today_label = widget.get("today_label") or DEFAULT_TODAY_LABEL
    tomorrow_label = widget.get("tomorrow_label") or DEFAULT_TOMORROW_LABEL
    until_label = widget.get("until_label") or DEFAULT_UNTIL_LABEL

    # The time is the one thing on a row you read before anything else, so it
    # gets its own tone: darker than the calendar name, lighter than the
    # summary. Overridable per widget, because how dark that lands depends on
    # how many grey levels the panel has.
    tijd_kleur = widget.get("time_color", COLOR_DARK_GRAY)

    show_calendar = widget.get("show_calendar", False)
    positie = widget.get("calendar_position", "inline")
    # int(...) because the size comes out of a config dict that the type
    # checker cannot see into; an empty field falls back to the default.
    naam_grootte = int(
        widget.get("calendar_font_size")
        or round(font_size * (0.65 if positie == "below_time" else 1.0))
    )
    font_naam = _load_font(naam_grootte, font=widget.get("font", "roboto"))
    # The calendar name is secondary to both the time and the summary, but at
    # COLOR_GRAY it came out as flat light grey with no black in it at all: on
    # a four-level panel everything above 87 lands on one tone. COLOR_DARK_GRAY
    # is the first step that actually reads darker. It is the same tone as the
    # time, and the difference with the next step up is 17 pixels on the whole
    # screen, so a second constant for it would be a number nobody can see.
    # The name stays lighter than the time through its smaller size.
    naam_kleur = widget.get("calendar_color", COLOR_DARK_GRAY)
    naam_breedte = round(widget.get("calendar_width", font_size * 3.4))
    naam_tekens = widget.get("calendar_max_chars")

    today = date.today()
    last_day = today + timedelta(
        days=int(widget.get("days", DEFAULT_CALENDAR_DAYS))
    )
    bottom = config.get("height", 0)
    huidige_dag: date | None = None

    rijen = _calendar_rows(events, today, last_day)
    for rij in rijen[:max_events]:
        event = rij.event
        dag, tijdstip = rij.day, rij.time

        if dag != huidige_dag:
            if huidige_dag is not None:
                y += day_gap
            # Only start a day when its heading and at least one event fit,
            # otherwise the screen ends on a heading with nothing under it.
            kop_hoogte = round(font_size * 0.95)
            if bottom and y + kop_hoogte + row_height > bottom:
                break
            draw.text(
                (x, y),
                _day_heading(
                    dag,
                    today,
                    day_names,
                    month_names,
                    today_label,
                    tomorrow_label,
                ),
                fill=COLOR_BLACK,
                font=font_day,
            )
            y += round(font_size * 0.95)
            huidige_dag = dag

        if bottom and y + row_height > bottom:
            break

        if tijdstip:
            draw.text((x, y), tijdstip, fill=tijd_kleur, font=font_row)
        tekst_x = x + time_width

        # A row is one line. An Enter typed in a title would otherwise reach
        # Pillow, which refuses to measure text with a line break and takes
        # the whole dashboard down with it. split() without an argument also
        # eats tabs, double spaces and the stray space at the end.
        samenvatting = " ".join(str(event.get("summary") or "").split())
        naam = (
            " ".join(str(event.get("calendar") or "").split())
            if show_calendar
            else ""
        )
        # Hard cut on character count keeps a name column the same width for
        # every row, which reads calmer than cutting on pixel width.
        if naam and naam_tekens:
            naam = naam[:naam_tekens].rstrip()

        if naam and positie == "below_time":
            draw.text(
                (x, y + round(font_size * 0.82)),
                _fit_text(draw, naam, font_naam, time_width - 4),
                fill=naam_kleur,
                font=font_naam,
            )
        elif naam and positie == "column":
            draw.text(
                (tekst_x, y),
                _fit_text(draw, naam, font_naam, naam_breedte - 6),
                fill=naam_kleur,
                font=font_naam,
            )
            tekst_x += naam_breedte
        elif naam:
            draw.text((tekst_x, y), naam, fill=naam_kleur, font=font_naam)
            tekst_x += round(draw.textlength(naam + " ", font=font_naam))

        # On the last day of a long event the end time goes after the
        # summary, not in the time column: that column only holds start
        # times, and "until 16:00" would not fit in it anyway.
        achter = f" {until_label} {rij.until}" if rij.until else ""
        _draw_rich_text(
            draw,
            (tekst_x, y),
            _fit_text_with_suffix(
                draw,
                samenvatting,
                achter,
                font_row,
                right_edge - tekst_x,
                emoji_font,
            ),
            font_row,
            emoji_font,
            COLOR_BLACK,
        )
        y += row_height


def render_clock(
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    config: DisplayConfig,
) -> None:
    """Draw a plain analog clock: a circle and two hands, nothing else.

    Shows the moment the dashboard was rendered, so you can tell at a glance
    how stale the screen is. Set offset_minutes to wind it forward by the
    average lag of the chain, which makes it a better estimate of the time
    right now. Pass "time" as "HH:MM" to draw a fixed time, which is what
    the tests do; offset_minutes is ignored then.

    Drawn four times oversized and scaled back down, because a small circle
    straight onto the canvas comes out visibly stepped. On a 2-bit panel the
    smoothed edge lands on the grey levels instead of disappearing.
    """
    x = widget.get("x", PADDING)
    y = widget.get("y", 0)
    straal = int(widget.get("radius", 18))
    rand = float(widget.get("circle_width", 1))
    wijzer = float(widget.get("hand_width", 2))
    stip = bool(widget.get("center_dot", False))
    kleur = widget.get("color", COLOR_BLACK)

    tijd = widget.get("time")
    if tijd:
        uur_str, _, min_str = str(tijd).partition(":")
        uren, minuten = int(uur_str), int(min_str or 0)
    else:
        # An e-ink screen is always behind: this image was rendered, then
        # picked up, then drawn, each on its own schedule. offset_minutes
        # winds the clock forward by the average of that lag, so the hands
        # are a better guess at the time you are reading them.
        nu = datetime.now() + timedelta(
            minutes=float(widget.get("offset_minutes", 0))
        )
        uren, minuten = nu.hour, nu.minute

    schaal = 4
    zijde = (straal * 2 + 2) * schaal
    doek = Image.new("L", (zijde, zijde), COLOR_WHITE)
    tekenaar = ImageDraw.Draw(doek)
    mid = zijde / 2
    r_groot = straal * schaal

    tekenaar.ellipse(
        [mid - r_groot, mid - r_groot, mid + r_groot, mid + r_groot],
        outline=kleur,
        width=max(1, round(rand * schaal)),
    )

    def hand(hoek_graden: float, lengte: float, dikte: float) -> None:
        hoek = math.radians(hoek_graden - 90)
        tekenaar.line(
            [
                (mid, mid),
                (mid + math.cos(hoek) * lengte, mid + math.sin(hoek) * lengte),
            ],
            fill=kleur,
            width=max(1, round(dikte * schaal)),
        )

    hand((uren % 12 + minuten / 60) * 30, r_groot * 0.52, wijzer)
    hand(minuten * 6, r_groot * 0.78, wijzer * 0.8)

    if stip:
        punt = max(1, round(wijzer * schaal * 0.9))
        tekenaar.ellipse(
            [mid - punt, mid - punt, mid + punt, mid + punt], fill=kleur
        )

    zijde_klein = straal * 2 + 2
    klein = doek.resize((zijde_klein, zijde_klein), Image.Resampling.LANCZOS)

    doel = config.get("_image")
    if doel is not None:
        masker = klein.point(lambda p: 255 - p)
        doel.paste(klein, (int(x), int(y)), masker)


# Solid and hollow chess glyphs, U+265A..F and U+2654..9. A white piece is
# the solid glyph in white with the hollow one on top in black, so it keeps a
# white body on a grey square instead of showing the square through it.
_CHESS_SOLID: dict[str, str] = {
    "k": "♚",
    "q": "♛",
    "r": "♜",
    "b": "♝",
    "n": "♞",
    "p": "♟",
}
_CHESS_HOLLOW: dict[str, str] = {
    "k": "♔",
    "q": "♕",
    "r": "♖",
    "b": "♗",
    "n": "♘",
    "p": "♙",
}


def _parse_fen_board(fen: str) -> list[list[str]] | None:
    """Return the board of a FEN as 8 rows of 8 cells, rank 8 first.

    An empty cell is "". Only the piece placement is read; anything else
    in the FEN is ignored here. Returns None when it is not a valid board.
    """
    placement = fen.strip().split(" ")[0]
    rows = placement.split("/")
    if len(rows) != 8:
        return None
    board: list[list[str]] = []
    for row in rows:
        cells: list[str] = []
        for ch in row:
            if ch.isdigit():
                cells.extend([""] * int(ch))
            elif ch.lower() in _CHESS_SOLID:
                cells.append(ch)
            else:
                return None
        if len(cells) != 8:
            return None
        board.append(cells)
    return board


def _parse_square(name: str) -> tuple[int, int] | None:
    """Turn "e4" into (file, rank) counted from 0, so (4, 3)."""
    if len(name) != 2:
        return None
    file = ord(name[0]) - ord("a")
    rank = ord(name[1]) - ord("1")
    if 0 <= file < 8 and 0 <= rank < 8:
        return file, rank
    return None


def render_chess_board(
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    _config: DisplayConfig,
) -> None:
    """Draw a chess position from a FEN, for example a Lichess puzzle.

    Fields: fen, last_move in UCI ("a7a5", its two squares get a frame),
    size in pixels (rounded down to a multiple of 8), orientation ("auto"
    puts the side to move at the bottom, or "white" / "black"),
    coordinates, and dark_color for the dark squares.

    The pieces need the Noto Sans Symbols 2 font. An invalid FEN draws an
    empty frame with the raw text in it, so a broken template shows up on
    the screen instead of quietly drawing nothing.
    """
    x = int(widget.get("x", PADDING))
    y = int(widget.get("y", 0))
    square = max(4, int(widget.get("size", 216)) // 8)
    side = square * 8
    fen = str(widget.get("fen", ""))
    dark = int(widget.get("dark_color", COLOR_LIGHT_GRAY))

    board = _parse_fen_board(fen)
    if board is None:
        _LOGGER.warning("render_chess_board: not a valid FEN: %r", fen)
        draw.rectangle([x, y, x + side - 1, y + side - 1], outline=COLOR_BLACK)
        render_text_multiline(
            draw,
            {
                "x": x + 4,
                "y": y + 4,
                "w": side - 8,
                "text": fen or "(no FEN)",
                "font_size": max(8, square // 2),
            },
            {"width": x + side},
        )
        return

    orientation = widget.get("orientation", "auto")
    if orientation not in ("white", "black"):
        parts = fen.split()
        to_move = parts[1] if len(parts) > 1 else "w"
        orientation = "black" if to_move == "b" else "white"
    flipped = orientation == "black"

    def to_screen(file: int, rank: int) -> tuple[int, int]:
        """Top-left pixel of a square."""
        col = 7 - file if flipped else file
        row = rank if flipped else 7 - rank
        return x + col * square, y + row * square

    for rank in range(8):
        for file in range(8):
            if (file + rank) % 2 == 0:  # a1 is a dark square
                sx, sy = to_screen(file, rank)
                draw.rectangle(
                    [sx, sy, sx + square - 1, sy + square - 1], fill=dark
                )

    if widget.get("coordinates", True):
        coord_font = _load_font(max(7, round(square * 0.32)))
        inset = max(1, square // 14)
        for i in range(8):
            # Rank numbers in the left column, file letters along the
            # bottom row, each in the tone of the other square colour.
            file, rank = (7, i) if flipped else (0, i)
            sx, sy = to_screen(file, rank)
            tone = COLOR_WHITE if (file + rank) % 2 == 0 else dark
            draw.text(
                (sx + inset, sy + inset),
                str(rank + 1),
                font=coord_font,
                fill=tone,
            )
            file, rank = (i, 7) if flipped else (i, 0)
            sx, sy = to_screen(file, rank)
            tone = COLOR_WHITE if (file + rank) % 2 == 0 else dark
            draw.text(
                (sx + square - inset, sy + square - inset),
                "abcdefgh"[file],
                font=coord_font,
                fill=tone,
                anchor="rd",
            )

    last_move = str(widget.get("last_move", "")).strip()
    frame = max(1, square // 13)
    for name in (last_move[0:2], last_move[2:4]):
        pos = _parse_square(name)
        if pos is None:
            continue
        sx, sy = to_screen(*pos)
        draw.rectangle(
            [sx, sy, sx + square - 1, sy + square - 1],
            outline=COLOR_BLACK,
            width=frame,
        )

    piece_font = _load_font(round(square * 0.9), font="noto_symbols")
    for row, cells in enumerate(board):
        for file, piece in enumerate(cells):
            if not piece:
                continue
            sx, sy = to_screen(file, 7 - row)
            solid = _CHESS_SOLID[piece.lower()]
            # Centre on the solid glyph's ink, not on the font's line box,
            # which sits the pieces visibly too high.
            left, top, right, bottom = draw.textbbox(
                (0, 0), solid, font=piece_font
            )
            px = sx + (square - (right - left)) / 2 - left
            py = sy + (square - (bottom - top)) / 2 - top
            if piece.isupper():
                draw.text((px, py), solid, font=piece_font, fill=COLOR_WHITE)
                draw.text(
                    (px, py),
                    _CHESS_HOLLOW[piece.lower()],
                    font=piece_font,
                    fill=COLOR_BLACK,
                )
            else:
                draw.text((px, py), solid, font=piece_font, fill=COLOR_BLACK)

    draw.rectangle([x, y, x + side - 1, y + side - 1], outline=COLOR_BLACK)


def render_qr_code(
    draw: ImageDraw.ImageDraw,
    widget: Widget,
    _config: DisplayConfig,
) -> None:
    """Draw a QR code for the text in data, for example a URL.

    Fields: data (a template), module (pixels per module, default 3),
    border (white modules around it, default 2; the standard asks for 4,
    but a phone reads it fine with 2 on an otherwise white area), error
    (correction level l, m, q or h; default l, the smallest code) and
    color. The code is drawn with its top-left corner, quiet zone
    included, at x and y.

    Each module is a whole number of pixels and drawn without smoothing, so
    the edges stay sharp on e-ink. Data that does not fit draws an empty
    frame with the raw text in it, like an invalid FEN on the chess board.
    """
    import segno  # noqa: PLC0415, only needed by this widget

    x = int(widget.get("x", PADDING))
    y = int(widget.get("y", 0))
    data = str(widget.get("data", "")).strip()
    module = max(1, int(widget.get("module", 3)))
    border = max(0, int(widget.get("border", 2)))
    color = widget.get("color", COLOR_BLACK)
    if not data:
        return

    try:
        qr = segno.make(data, error=str(widget.get("error", "l")), micro=False)
    except (segno.DataOverflowError, ValueError) as err:
        _LOGGER.warning("render_qr_code: cannot encode %r: %s", data, err)
        draw.rectangle([x, y, x + 99, y + 99], outline=COLOR_BLACK)
        render_text_multiline(
            draw,
            {"x": x + 4, "y": y + 4, "w": 92, "text": data, "font_size": 10},
            {"width": x + 100},
        )
        return

    side = qr.symbol_size(border=border)[0] * module
    draw.rectangle([x, y, x + side - 1, y + side - 1], fill=COLOR_WHITE)
    for row, bits in enumerate(qr.matrix_iter(border=border)):
        for col, dark in enumerate(bits):
            if dark:
                left = x + col * module
                top = y + row * module
                draw.rectangle(
                    [left, top, left + module - 1, top + module - 1],
                    fill=color,
                )


_RENDERERS: dict[WidgetType, RendererFn] = {
    WidgetType.TEXT: render_text,
    WidgetType.TEXT_MULTILINE: render_text_multiline,
    WidgetType.LINE: render_line,
    WidgetType.SEPARATOR: render_separator,
    WidgetType.WEATHER: render_weather,
    WidgetType.SENSOR_ROWS: render_sensor_rows,
    WidgetType.DEVICE_BATTERY: render_device_battery,
    WidgetType.STATUS_ICONS: render_status_icons,
    WidgetType.WASTE_SCHEDULE: render_waste_schedule,
    WidgetType.CHART: render_chart,
    WidgetType.CALENDAR: render_calendar,
    WidgetType.CLOCK: render_clock,
    WidgetType.CHESS_BOARD: render_chess_board,
    WidgetType.QR_CODE: render_qr_code,
}


def render_dashboard(
    widget_list: list[Widget],
    config: DisplayConfig,
) -> bytes:
    """Render all widgets onto a grayscale canvas and return PNG bytes."""
    config = {"width": 600, "height": 800, **config}
    w = config["width"]
    h = config["height"]
    img = Image.new("L", (w, h), COLOR_WHITE)
    config["_image"] = img
    draw = ImageDraw.Draw(img)

    for widget in widget_list:
        widget_type = widget.get("type")
        if widget_type is None:
            _LOGGER.warning("render_dashboard: widget has no type: %r", widget)
            continue
        renderer = _RENDERERS.get(widget_type)
        if renderer is None:
            _LOGGER.warning(
                "render_dashboard: unknown widget type %r, skipping",
                widget_type,
            )
            continue
        _LOGGER.debug(
            "render_dashboard: rendering widget type=%s entity=%s",
            widget_type,
            widget.get("entity", "N/A"),
        )
        renderer(draw, widget, config)

    mn, mx = img.getextrema()
    _LOGGER.debug(
        "render_dashboard: pre-optimize pixel range min=%d max=%d",
        mn,
        mx,
    )

    rotation = config.get("rotation", 0)
    if rotation:
        img = img.rotate(rotation, expand=True)

    img = optimize_for_eink(img, config)

    _LOGGER.debug(
        "render_dashboard: post-optimize mode=%s size=%s",
        img.mode,
        img.size,
    )

    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()
