"""Centralized, overridable publication-grade Matplotlib style configuration."""

from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Optional, Tuple

import matplotlib as mpl
from matplotlib import font_manager


@dataclass
class PlotConfig:
    """Publication-ready figure style parameters (all fields overridable)."""

    # Typography
    preferred_font: str = "Times New Roman"
    fallback_font: str = "Arial"
    font_size: float = 12.0

    # Axes & ticks
    axis_linewidth: float = 0.8
    tick_length: float = 4.5  # tunable 4~5 pt
    tick_width: float = 0.8
    labelpad: float = 12.0  # tunable 10~15 pt

    # Line widths
    main_lw: float = 2.2  # tunable 2.0~2.5 pt
    ref_lw: float = 1.7  # tunable 1.5~2.0 pt

    # Export resolution & dimensions
    dpi: int = 600  # tunable 600~1200
    figsize: Tuple[float, float] = (7.2, 4.8)
    figsize_wide: Tuple[float, float] = (10.5, 4.6)
    figsize_tall: Tuple[float, float] = (8.5, 6.0)

    # Grid & legend
    grid_alpha: float = 0.25
    grid_linestyle: str = "--"


def resolve_font_family(
    preferred: str = "Times New Roman", fallback: str = "Arial"
) -> str:
    """Return preferred font if installed, otherwise fallback font."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    if preferred in available:
        return preferred
    if fallback in available:
        return fallback
    return "DejaVu Sans"


def merge_plot_config(
    base: Optional[PlotConfig] = None,
    style_overrides: Optional[Dict[str, Any]] = None,
) -> PlotConfig:
    """Return a PlotConfig with optional dictionary overrides applied."""
    cfg = base if base is not None else PlotConfig()
    if not style_overrides:
        return cfg
    valid_keys = set(asdict(cfg).keys())
    filtered = {k: v for k, v in style_overrides.items() if k in valid_keys}
    if "figsize" in filtered and isinstance(filtered["figsize"], list):
        filtered["figsize"] = tuple(filtered["figsize"])
    if "figsize_wide" in filtered and isinstance(filtered["figsize_wide"], list):
        filtered["figsize_wide"] = tuple(filtered["figsize_wide"])
    if "figsize_tall" in filtered and isinstance(filtered["figsize_tall"], list):
        filtered["figsize_tall"] = tuple(filtered["figsize_tall"])
    return replace(cfg, **filtered)


def apply_plot_style(
    cfg: Optional[PlotConfig] = None,
    style_overrides: Optional[Dict[str, Any]] = None,
) -> PlotConfig:
    """Apply publication style to Matplotlib rcParams and return the active PlotConfig."""
    active = merge_plot_config(cfg, style_overrides)
    chosen_font = resolve_font_family(active.preferred_font, active.fallback_font)

    mpl.rcParams.update(
        {
            "font.family": "sans-serif" if chosen_font == active.fallback_font else "serif",
            "font.serif": [active.preferred_font, "DejaVu Serif"],
            "font.sans-serif": [active.fallback_font, "DejaVu Sans"],
            "font.size": active.font_size,
            "axes.labelsize": active.font_size,
            "xtick.labelsize": active.font_size,
            "ytick.labelsize": active.font_size,
            "legend.fontsize": max(9.0, active.font_size - 1.0),
            "axes.linewidth": active.axis_linewidth,
            "xtick.major.size": active.tick_length,
            "ytick.major.size": active.tick_length,
            "xtick.major.width": active.tick_width,
            "ytick.major.width": active.tick_width,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.labelpad": active.labelpad,
            "lines.linewidth": active.main_lw,
            "figure.dpi": active.dpi,
            "savefig.dpi": active.dpi,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "mathtext.fontset": "stix",
        }
    )
    return active


def style_axes(ax: Any, cfg: PlotConfig) -> None:
    """Enforce spine width, tick length, and subtle grid on an Axes instance."""
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_linewidth(cfg.axis_linewidth)
    ax.tick_params(
        axis="both",
        which="major",
        length=cfg.tick_length,
        width=cfg.tick_width,
        labelsize=cfg.font_size,
    )
    ax.grid(True, linestyle=cfg.grid_linestyle, alpha=cfg.grid_alpha, linewidth=0.6)
    ax.set_axisbelow(True)
