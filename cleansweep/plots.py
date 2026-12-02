"""Figures made by ``cleansweep inspect``."""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import seaborn as sns
from dataclasses import dataclass
from typing import Tuple, Union
from abc import ABC, abstractmethod
from cleansweep.typing import File
from typing_extensions import Self
import pandas as pd
import joblib

@dataclass
class Plot(ABC):
    """Base class for CleanSweep figures.

    Parameters
    ----------
    figsize : tuple of int, optional
        Width and height of the figure, in inches. Defaults to ``(6, 5)``.
    rows : int, optional
        Number of rows of subplots. Defaults to 1.
    columns : int, optional
        Number of columns of subplots. Defaults to 1.
    """

    figsize: Tuple[int, int] = (6,5)
    rows: int = 1
    columns: int = 1

    @abstractmethod
    def plot(
        self,
        ax: Union[plt.Axes, None]
    ) -> plt.Axes:
        """Set the plot style and create the axes if needed.

        Subclasses call this method first and then draw on the returned axes.

        Parameters
        ----------
        ax : matplotlib.axes.Axes or None
            Axes to draw on. If None, creates a new figure.

        Returns
        -------
        matplotlib.axes.Axes
            Axes to draw on.
        """

        sns.set_theme("talk")
        sns.set_style("whitegrid")

        # If no axes were provided, create
        if ax is None:
            _, ax = plt.subplots(
                self.rows,
                self.columns,
                constrained_layout = True,
                figsize = self.figsize
            )

        return ax

    def save(
        self,
        path: File
    ) -> Self:
        """Save the current figure.

        Parameters
        ----------
        path : File
            Output file. The format is taken from the file extension (e.g.
            ``.png``, ``.pdf``).

        Returns
        -------
        Plot
            This object.
        """

        plt.savefig(path)

        return self

    def config_axes(
        self,
        ax: plt.Axes,
        *,
        move_legend: bool = True,
        legend_title = None,
        grid: bool = True,
        xlabel = None,
        ylabel = None,
        xlog: bool = False,
        ylog: bool = False,
        xrotation = None,
        ypercent: bool = False,
        title = None,
        xlim = None,
        ylim = None,
        xticks = None,
        xticklabels = None,
        yticks = None,
        yticklabels = None,
        despine: bool = True
    ) -> plt.Axes:
        """Apply common formatting to a set of axes.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axes to format.
        move_legend : bool, optional
            If True and the axes have a legend, redraws it. In all cases an
            existing legend is moved to the right of the plot. Defaults to True.
        legend_title : str or None, optional
            Title of the legend. Defaults to None.
        grid : bool, optional
            If True, draws a light grid. Defaults to True.
        xlabel, ylabel, title : str or None, optional
            Axis labels and title. Default to None.
        xlog, ylog : bool, optional
            If True, uses a log scale on that axis. Default to False.
        xrotation : float or None, optional
            Rotation of the x tick labels, in degrees. Defaults to None.
        ypercent : bool, optional
            If True, formats y tick labels as percentages (of 1). Defaults to
            False.
        xlim, ylim : tuple or None, optional
            Axis limits. Default to None.
        xticks, xticklabels, yticks, yticklabels : list or None, optional
            Not applied; kept for compatibility. Default to None.
        despine : bool, optional
            If True, removes the top and right spines. Defaults to True.

        Returns
        -------
        matplotlib.axes.Axes
            The formatted axes.
        """

        if despine:
            sns.despine(ax=ax)

        if not ax.get_legend() is None:
            if move_legend:
                ax.legend()

            sns.move_legend(
                ax,
                loc="center left",
                bbox_to_anchor=(1, 0.5),
                frameon=False,
                title=legend_title
            )

        elif not ax.get_legend() is None:
            sns.move_legend(
                ax,
                loc="best",
                frameon=False,
                title=legend_title
            )


        if grid:
            ax.grid(alpha=.1)

        ax.set(
            ylabel = ylabel,
            xlabel = xlabel,
            title = title
        )

        if xlog:
            ax.set_xscale("log")

        if ylog:
            ax.set_yscale("log")

        if xticks is None:
            xticks = ax.get_xticks()
        if xticklabels is None:
            xticklabels = xticks

        if yticks is None:
            yticks = ax.get_yticks()
        if yticklabels is None:
            yticklabels = yticks

        if xrotation:
            ax.set_xticks(
                ax.get_xticks(),
                ax.get_xticklabels(),
                va="top",
                ha="right" if xrotation != 90 else "center",
                rotation=xrotation
            )

        if xlim is not None: ax.set_xlim(xlim)
        if ylim is not None: ax.set_ylim(ylim)

        if ypercent:
            ax.yaxis.set_major_formatter(
                PercentFormatter(1, 0)
            )

        return ax



class AlleleDepthsPlot(Plot):
    """Scatter plot of the reference and alternate allele depths of each variant.

    Points are coloured by FILTER value and sized by CleanSweep score.
    """

    def plot(
        self,
        vcf: pd.DataFrame,
        *,
        log: bool = True,
        ax: Union[plt.Axes, None] = None
    ) -> plt.Axes:
        """Draw the allele depths plot.

        Parameters
        ----------
        vcf : pandas.DataFrame
            Records of a VCF written by ``cleansweep filter``, with ``ref_bc``,
            ``alt_bc``, ``filter``, ``p_alt`` and ``chrom`` columns.
        log : bool, optional
            If True, uses log scales on both axes. Defaults to True.
        ax : matplotlib.axes.Axes or None, optional
            Axes to draw on. If None, creates a new figure. Defaults to None.

        Returns
        -------
        matplotlib.axes.Axes
            Axes with the plot. Its title is the contig of the first record.

        Raises
        ------
        ValueError
            If a column is missing or ``vcf`` is empty.
        """

        ax = super().plot(ax)

        self.__validate(vcf)

        sns.scatterplot(
            vcf,
            x = "ref_bc",
            y = "alt_bc",
            hue = "filter",
            palette = "Set1",
            alpha = .3,
            size = "p_alt",
            size_norm=(-.01,1),
            hue_order = [
                "FAIL",
                "PASS",
                "RefVar",
                "LowAltBC",
                "LowCov"
            ],
            ax = ax
        )

        self.config_axes(
            ax = ax,
            move_legend = True,
            legend_title = "CleanSweep\nfilter",
            xlabel = "Reference allele depth",
            ylabel = "Alternate allele depth",
            ylog = log,
            xlog = log,
            title = str(vcf.chrom.iloc[0])
        )

        return ax

    def __validate(
        self,
        vcf: pd.DataFrame
    ) -> Self:
        """Check that a VCF DataFrame can be plotted.

        Parameters
        ----------
        vcf : pandas.DataFrame
            Records to plot.

        Returns
        -------
        AlleleDepthsPlot
            This object.

        Raises
        ------
        ValueError
            If a required column is missing or ``vcf`` is empty.
        """

        for attr in [
            "ref_bc",
            "alt_bc",
            "filter",
            "p_alt",
            "chrom"
        ]:
            if not attr in vcf:
                raise ValueError(
                    f"The VCF does not have a \"{attr}\" column."
                )

        if not len(vcf):
            raise ValueError(
                "Got an empty VCF."
            )

        return self

class QueryDepthsPlot(Plot):
    """Histogram of the depth of coverage at sites unique to the target strain.

    A dashed line marks the estimated depth of coverage of the target strain.
    """

    def plot(
        self,
        cleansweep: File,
        *,
        log: bool = True,
        bins: Union[None, int] = None,
        title: str = "",
        ax: Union[plt.Axes, None] = None
    ) -> plt.Axes:
        """Draw the depth of coverage histogram.

        Parameters
        ----------
        cleansweep : File
            ``cleansweep.filter.swp`` file written by ``cleansweep filter``.
        log : bool, optional
            If True, uses a log scale on the x axis. Defaults to True.
        bins : int or None, optional
            Number of histogram bins. Defaults to None (10 bins).
        title : str, optional
            Title of the plot. Defaults to no title.
        ax : matplotlib.axes.Axes or None, optional
            Axes to draw on. If None, creates a new figure. Defaults to None.

        Returns
        -------
        matplotlib.axes.Axes
            Axes with the plot.
        """

        # Load CleanSweep filter
        cleansweep_obj = joblib.load(
            cleansweep
        )

        ax = super().plot(ax)

        sns.histplot(
            pd.Series(
                    cleansweep_obj.coverage_estimator.depths
                ).rename("depths") \
                .to_frame(),
            x = "depths",
            bins = bins if bins else 10,
            color = ".3",
            log_scale = log,
            ax = ax
        )

        ax.vlines(
            cleansweep_obj.query_coverage,
            *ax.get_ylim(),
            ls = "--",
            color = ".8",
            label = "Estimated mean\nquery depth\nof coverage"
        )

        self.config_axes(
            ax = ax,
            move_legend = False,
            xlabel = "Depth of coverage",
            ylabel = "Number of sites",
            title = title
        )

        return ax
