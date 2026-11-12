"""
Command-line options shared by ``cleansweep filter`` and ``cleansweep call``.
"""

import argparse

from cleansweep.filter import FilterParameters
from cleansweep.logs import log_to_file  # noqa: F401 (re-exported for the CLI modules)

_DEFAULTS = FilterParameters()


def add_filter_model_options(parser: argparse.ArgumentParser) -> None:
    """
    Add the options of the filter's models (the fields of :class:`FilterParameters`, except
    ``threads`` and ``seed``, which each command adds itself).

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser.
    """
    d = _DEFAULTS

    qc = parser.add_argument_group(
        "Candidates and quality control",
        "Which alleles are evaluated, and the depth rules applied to every line of the VCF.")
    qc.add_argument("--min-alt-bc", "-a", type=int, default=d.min_alt_bc,
                    help="Alt alleles with at least this many reads in the bcftools mpileup "
                    "VCF are evaluated (candidates, or marker-site alleles). 5 and 10 gave the "
                    "same recall in the benchmark; 2 gives far too many error candidates at "
                    "1000x. Defaults to %(default)s.")
    qc.add_argument("--min-ref-bc", "-r", type=int, default=d.min_ref_bc,
                    help="At a site with fewer reads with the reference allele, the target is "
                    "taken not to carry it, and an alt allele is called (FILTER LowRefBC). "
                    "Defaults to %(default)s.")
    qc.add_argument("--min-depth", "-dp", type=int, default=d.min_depth,
                    help="Positions with a lower total depth get no call (FILTER LowCov). "
                    "Defaults to %(default)s.")
    qc.add_argument("--min-base-quality", type=int, default=d.min_base_quality,
                    help="Bases of lower quality (Phred) are not counted, by bcftools mpileup "
                    "and by the estimator. Defaults to %(default)s.")

    reads = parser.add_argument_group(
        "Read filters",
        "Which reads the estimator uses at a site (also for the filtered depths).")
    reads.add_argument("--window", type=int, default=d.window,
                       help="Full width of the window around a site, in bp: markers and read "
                       "bases within window/2 are used. Defaults to %(default)s.")
    reads.add_argument("--min-mapping-quality", type=int, default=d.min_mapping_quality,
                       help="Reads (read pairs) with an alignment of lower mapping quality in "
                       "the window are not used. Defaults to %(default)s.")
    reads.add_argument("--max-soft-clipped", type=int, default=d.max_soft_clipped,
                       help="Reads with more soft-clipped bases in the window (summed over "
                       "their alignments) are not used. A negative value turns the check "
                       "off. Defaults to %(default)s.")

    linkage = parser.add_argument_group(
        "Sites with markers (LINKAGE)",
        "Reads are assigned to the target, the background strains or an unknown strain using "
        "the SNP markers within the window.")
    linkage.add_argument("--unknown-divergence", type=float, default=d.unknown_divergence,
                         help="Per-site probability that the unknown strain (a background "
                         "strain without a reference) differs from the target reference. "
                         "Defaults to %(default)s.")
    linkage.add_argument("--joint-em", action=argparse.BooleanOptionalAction,
                         default=d.joint_em,
                         help="Also use the reads' bases at the site, with allele fractions "
                         "per source, when assigning reads. Defaults to %(default)s.")
    linkage.add_argument("--base-count-kind", choices=["hard", "soft"],
                         default=d.base_count_kind,
                         help="hard: count the reads whose most likely source is the target; "
                         "soft: the reads with P(target) >= 0.5. Defaults to %(default)s.")
    linkage.add_argument("--min-allele-reads", type=int, default=d.min_allele_reads,
                         help="Minimum reads (assigned to the target, or the filtered depth "
                         "without markers) for an allele to be called. Defaults to "
                         "%(default)s.")
    linkage.add_argument("--min-af", "-af", type=float, default=d.min_af,
                         help="Minimum estimated allele fraction for an allele to be called. "
                         "Defaults to %(default)s.")
    linkage.add_argument("--exclude-called-variants", action=argparse.BooleanOptionalAction,
                         default=d.exclude_called_variants,
                         help="Estimate in two passes: positions called in the first pass are "
                         "left out of the read likelihoods of the sites near them in the "
                         "second. Defaults to %(default)s.")
    linkage.add_argument("--depth-check", action=argparse.BooleanOptionalAction,
                         default=d.depth_check,
                         help="Check predictions of 2+ alleles against the target's depth of "
                         "coverage. Defaults to %(default)s.")
    linkage.add_argument("--multiallelic-prior", type=float, default=d.multiallelic_prior,
                         help="Prior probability that a site where 2+ alleles are predicted "
                         "is multiallelic (depth check). Defaults to %(default)s.")

    coverage = parser.add_argument_group(
        "Target depth of coverage",
        "A negative binomial fitted to the central filtered depths at the gaps (regions of "
        "the target no background reference aligns to).")
    coverage.add_argument("--n-coverage-sites", "-Nc", type=int, default=d.n_coverage_sites,
                          help="Gap positions drawn for the fit. Defaults to %(default)s.")
    coverage.add_argument("--coverage-lower", type=float, default=d.coverage_lower,
                          help="Lower bound of the central depths, as a multiple of their "
                          "median. Defaults to %(default)s.")
    coverage.add_argument("--coverage-upper", type=float, default=d.coverage_upper,
                          help="Upper bound of the central depths, as a multiple of their "
                          "median. Defaults to %(default)s.")

    depth = parser.add_argument_group(
        "Sites without markers (DEPTH)",
        "Each candidate is decided from its allele depths: the target's depth of coverage "
        "against the depth of background alleles.")
    depth.add_argument("--background-sites", type=int, default=d.background_sites,
                       help="Marker sites (drawn in 5 kb blocks) whose alt depths give the "
                       "depth of background alleles. 0 uses every marker site. Defaults to "
                       "%(default)s.")
    depth.add_argument("--depth-cutoff-quantile", type=float, default=d.depth_cutoff_quantile,
                       help="A hypothesis is ruled out if the depth it gives the target is "
                       "below this quantile of the target's depth of coverage. Defaults to "
                       "%(default)s.")
    depth.add_argument("--min-mean-mapping-quality", type=float,
                       default=d.min_mean_mapping_quality,
                       help="Sites whose alignments have a lower mean mapping quality get no "
                       "call (FILTER LowMQ). 0 turns the check off. Defaults to %(default)s.")


def filter_parameters(args: dict) -> FilterParameters:
    """
    Build :class:`FilterParameters` from parsed command-line arguments.

    Parameters
    ----------
    args : dict
        Parsed arguments (``vars(namespace)``), with every model option, ``threads`` and
        ``seed``.

    Returns
    -------
    FilterParameters
        The parameters. A negative ``max_soft_clipped`` turns the soft-clip check off.
    """
    names = FilterParameters.__dataclass_fields__.keys()
    values = {name: args[name] for name in names if name in args}
    if values.get("max_soft_clipped") is not None and values["max_soft_clipped"] < 0:
        values["max_soft_clipped"] = None
    return FilterParameters(**values)
