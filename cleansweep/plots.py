"""
Plots of ``cleansweep inspect``.

- :class:`AlleleDepthsPlot`: reference vs alt allele depth of the lines at positions with
  candidate alleles, coloured by FILTER (optionally one panel per METHOD).
- :class:`QueryDepthsPlot`: the filtered depths of the gap positions drawn, with the fitted
  negative binomial of the target's depth of coverage and the central bounds (from the .csp).
- :class:`BackgroundDepthsPlot`: the alt depths of the background sites, with their KDE.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps
import seaborn as sns

from cleansweep.summary import FilterSummary
from cleansweep.typing import File

#: FILTER values, in plotting order.
FILTER_ORDER = ["PASS", "LowRefBC", "FAIL", "RefVar", "NoCall", "LowMQ", "LowAltBC", "LowCov"]


@dataclass
class Plot(ABC):
    """
    A figure.

    Parameters
    ----------
    figsize : tuple of int
        Figure size, in inches. Defaults to (6, 5).
    """

    figsize: Tuple[int, int] = (6, 5)

    def new_axes(self, n_columns: int = 1):
        """A new figure with n_columns panels, in CleanSweep's style."""
        sns.set_theme(context="talk", style="whitegrid")
        self.figure, axes = plt.subplots(1, n_columns, constrained_layout=True,
                                         figsize=(self.figsize[0] * n_columns, self.figsize[1]),
                                         squeeze=False, sharey=True)
        return axes[0]

    @abstractmethod
    def plot(self, *args, **kwargs):
        """Draw the plot."""

    def save(self, path: File) -> "Plot":
        """
        Save the figure, and close it.

        Parameters
        ----------
        path : str or Path
            Output file; the format follows the extension.
        """
        self.figure.savefig(path, bbox_inches="tight")
        return self

    def close(self) -> None:
        """Close the figure."""
        plt.close(self.figure)


class AlleleDepthsPlot(Plot):
    """Reference vs alt allele depth, coloured by FILTER."""

    def plot(self, variants: pd.DataFrame, *, log: bool = True, by_method: bool = False,
             title: Optional[str] = None):
        """
        Draw the plot.

        Parameters
        ----------
        variants : pandas.DataFrame
            Lines of the positions with candidate alleles (see
            :func:`cleansweep.vcf.read_variants`), with columns RD, AD, filter and METHOD.
        log : bool
            Log scales (symmetric, so depths of 0 are shown). Defaults to True.
        by_method : bool
            One panel per METHOD. Defaults to False.
        title : str, optional
            Title.

        Raises
        ------
        ValueError
            If there are no lines.
        """
        if variants.empty:
            raise ValueError("No lines at positions with candidate alleles to plot.")
        methods = [method for method in ("LINKAGE", "DEPTH", "MARKER")
                   if method in set(variants["METHOD"])] if by_method else [None]
        axes = self.new_axes(len(methods))
        hue_order = [name for name in FILTER_ORDER if name in set(variants["filter"])]
        for ax, method in zip(axes, methods):
            data = variants if method is None else variants[variants["METHOD"] == method]
            sns.scatterplot(data, x="RD", y="AD", hue="filter", hue_order=hue_order,
                            palette="Set1", alpha=.5, s=20, ax=ax,
                            legend=ax is axes[-1])
            if log:
                ax.set_xscale("symlog", linthresh=1)
                ax.set_yscale("symlog", linthresh=1)
            ax.set(xlabel="Reference allele depth (RD)", ylabel="Alt allele depth (AD)",
                   title=method if method is not None else (title or ""))
            sns.despine(ax=ax)
        if axes[-1].get_legend() is not None:
            sns.move_legend(axes[-1], loc="center left", bbox_to_anchor=(1, 0.5),
                            frameon=False, title="FILTER")
        return axes


class QueryDepthsPlot(Plot):
    """The target's depth of coverage at the gaps, with the fitted negative binomial."""

    def plot(self, summary: FilterSummary, *, log: bool = False, bins: Optional[int] = None,
             title: str = ""):
        """
        Draw the plot.

        Parameters
        ----------
        summary : FilterSummary
            The summary of the run (.csp).
        log : bool
            Log scale for the counts. Defaults to False.
        bins : int, optional
            Histogram bins. Defaults to one per depth.
        title : str
            Title.
        """
        ax = self.new_axes()[0]
        coverage = summary.coverage
        depths = np.asarray(coverage.depths)
        if bins is None:
            bins = np.arange(depths.min(), depths.max() + 2) - 0.5 if len(depths) else 10
        ax.hist(depths, bins=bins, color=".6", label="Gap positions")

        # The fitted NB, scaled to the number of positions
        support = np.arange(max(int(depths.min()) if len(depths) else 0, 0),
                            int(depths.max()) + 1 if len(depths) else 1)
        bin_width = 1 if np.ndim(bins) else (depths.max() - depths.min() + 1) / bins
        ax.plot(support, sps.nbinom(coverage.r, coverage.p).pmf(support) * len(depths)
                * bin_width, color="C0", label="Fitted NB")
        for bound in (coverage.lower_depth, coverage.upper_depth):
            ax.axvline(bound, linestyle="--", color=".3", linewidth=1)
        ax.axvline(coverage.mean, color="C3", linewidth=1, label=f"NB mean ({coverage.mean:.1f})")
        if log:
            ax.set_yscale("log")
        ax.set(xlabel="Filtered depth of coverage", ylabel="Positions", title=title)
        ax.legend(frameon=False, fontsize="small")
        sns.despine(ax=ax)
        return ax


class BackgroundDepthsPlot(Plot):
    """Alt depths at the background sites, with their kernel density estimate."""

    def plot(self, summary: FilterSummary, *, title: str = ""):
        """
        Draw the plot.

        Parameters
        ----------
        summary : FilterSummary
            The summary of the run (.csp).
        title : str
            Title.

        Raises
        ------
        ValueError
            If the summary has no background sites.
        """
        depths = pd.to_numeric(summary.background.sites.get("alt_depth"), errors="coerce") \
            .dropna().to_numpy()
        if len(depths) == 0:
            raise ValueError("The summary has no background sites.")
        ax = self.new_axes()[0]
        ax.hist(depths, bins=50, density=True, color=".6", label="Background sites")
        if len(depths) > 1 and np.ptp(depths) > 0:
            grid = np.linspace(0, depths.max() * 1.1, 400)
            ax.plot(grid, sps.gaussian_kde(depths)(grid), color="C0", label="KDE")
        ax.set(xlabel="Filtered alt allele depth", ylabel="Density", title=title)
        ax.legend(frameon=False, fontsize="small")
        sns.despine(ax=ax)
        return ax
