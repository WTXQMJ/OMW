"""Centralized, overridable publication-grade Matplotlib style configuration."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import matplotlib as mpl
from matplotlib import font_manager
import matplotlib.pyplot as plt


@dataclass
class PlotConfig:
    """Publication-ready figure style parameters (all fields overridable)."""

    # Typography
    preferred_font: str = "Times New Roman"
    fallback_font: str = "Arial"
    font_size: float = 12.0

    # Axes & ticks
    axes_linewidth: float = 0.8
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
    normalized = dict(style_overrides)
    if "axis_linewidth" in normalized and "axes_linewidth" not in normalized:
        normalized["axes_linewidth"] = normalized.pop("axis_linewidth")
    valid_keys = set(asdict(cfg).keys())
    filtered = {k: v for k, v in normalized.items() if k in valid_keys}
    for key in ("figsize", "figsize_wide", "figsize_tall"):
        if key in filtered and isinstance(filtered[key], list):
            filtered[key] = tuple(filtered[key])
    return replace(cfg, **filtered)


def get_plot_style(
    style_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return the resolved publication style dictionary with optional overrides."""
    cfg = merge_plot_config(None, style_overrides)
    style = asdict(cfg)
    style["axis_linewidth"] = cfg.axes_linewidth
    style["resolved_font"] = resolve_font_family(
        cfg.preferred_font, cfg.fallback_font
    )
    return style


def apply_plot_style(
    style_overrides: Optional[Dict[str, Any]] = None,
    cfg: Optional[PlotConfig] = None,
) -> Dict[str, Any]:
    """Apply publication style to Matplotlib rcParams and return active style dict."""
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
            "axes.linewidth": active.axes_linewidth,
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
    out = asdict(active)
    out["axis_linewidth"] = active.axes_linewidth
    out["resolved_font"] = chosen_font
    return out


def style_axes(
    ax: Any,
    style: Union[PlotConfig, Dict[str, Any]],
    show_right_spine: bool = False,
) -> None:
    """Enforce spine width, tick length, and subtle grid on an Axes instance."""
    cfg = merge_plot_config(None, style) if isinstance(style, dict) else style
    spines_to_style = ("left", "bottom", "right") if show_right_spine else ("left", "bottom")
    for spine_name in spines_to_style:
        ax.spines[spine_name].set_visible(True)
        ax.spines[spine_name].set_linewidth(cfg.axes_linewidth)
    if not show_right_spine:
        ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.tick_params(
        axis="both",
        which="major",
        length=cfg.tick_length,
        width=cfg.tick_width,
        labelsize=cfg.font_size,
    )
    if not show_right_spine:
        ax.grid(True, linestyle=cfg.grid_linestyle, alpha=cfg.grid_alpha, linewidth=0.6)
        ax.set_axisbelow(True)


def save_figure(
    fig: plt.Figure,
    out_path: Union[str, Path],
    dpi: Optional[int] = None,
) -> Path:
    """Enforce no-title iron rule, save figure to disk, and close it."""
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.set_text("")
    for ax in fig.get_axes():
        ax.set_title("")
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_dpi = int(dpi if dpi is not None else mpl.rcParams.get("savefig.dpi", 600))
    fig.savefig(target, dpi=save_dpi, bbox_inches="tight")
    plt.close(fig)
    return target
