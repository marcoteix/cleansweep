Output files
============

The VCF (``cleansweep.variants.vcf.gz``)
----------------------------------------

Written by ``cleansweep filter`` (bgzipped, with a ``.tbi`` index). VCFv4.2, one sample column,
``FORMAT=GT``; QUAL and ID are ".".

**Lines.** Every position of the target that reads cover is written (``cleansweep collection``
needs them all), one line per alt allele:

- At a position with candidate alleles (or marker-site alleles with at least ``--min-alt-bc``
  reads): one line per such alt, plus one per allele called by the estimator that has fewer
  reads (no candidate line).
- At any other position: one line, whose ALT is the most common non-reference base with at
  least one read (ties: A, C, G, T order), or "." if there is none. Its FILTER is LowAltBC (or
  LowCov).

Other alts at a candidate position (below ``--min-alt-bc`` and not called) get no line; their
reads are counted in BC. ``--variants-only`` writes only the positions with candidate or called
alleles.

**GT** is 1 where the target carries the line's alt (FILTER PASS or LowRefBC), 0 where it does
not, and "." where there is no call. ``bcftools view -f PASS,LowRefBC`` (or
``bcftools view -i 'GT="1"'``) gives exactly the target's variants.

FILTER
~~~~~~

Assigned in this order:

=========  ===  ================================================================================
FILTER     GT   Meaning
=========  ===  ================================================================================
LowCov     .    Total depth (DP) below ``--min-depth``.
LowRefBC   1    The alt is called, and fewer than ``--min-ref-bc`` reads carry the reference
                allele: the target is taken not to carry it (see :doc:`method`).
PASS       1    The alt is called.
RefVar     0    Marker site: the alt is attributed to background strains.
LowAltBC   0    Fewer than ``--min-alt-bc`` reads with the alt: not evaluated.
LowMQ      .    No markers nearby, and the mean mapping quality is below
                ``--min-mean-mapping-quality``.
NoCall     .    The estimator gave no estimate: no reads left after the read filters, the depths
                fit neither hypothesis, a depth is unknown, or the depth model is unavailable.
FAIL       0    Evaluated: the target does not carry this alt.
=========  ===  ================================================================================

At a LowRefBC site, the alt lines that are not called keep their usual FILTER (e.g. FAIL or
NoCall) and get GT 0.

INFO
~~~~

Site-level fields are repeated on every line of the position. A missing field means "not
available".

==========  =========  ======  ========================================================================
Field       Type       Level   Meaning
==========  =========  ======  ========================================================================
DP          Integer    site    Total depth: reads with a base of quality ≥ ``--min-base-quality``, any
                               mapping quality, overlapping mates counted once (bcftools mpileup).
BC          4 Integer  site    Total reads with A, C, G and T.
RD          Integer    site    Total reads with the reference allele.
AD          Integer    allele  Total reads with this alt allele.
FDP, FRD    Integer    site    Filtered depth and filtered reference depth: the reads the estimator
                               would use. Only where counted (sites without markers, background
                               sites).
FAD         Integer    allele  Filtered reads with this alt allele.
TRD         Integer    site    LINKAGE: reads assigned to the target with the reference allele, after
                               the depth check.
TAD         Integer    allele  LINKAGE: reads assigned to the target with this alt, after the depth
                               check.
AF          Float      allele  Estimated fraction of this alt in the target: posterior mode (LINKAGE),
                               or 0/1 (DEPTH).
AFLO, AFHI  Float      allele  LINKAGE: 95% credible interval of AF.
RAF         Float      site    Estimated fraction of the reference allele in the target.
PT          Float      allele  DEPTH: posterior probability that the target carries this alt.
MLOD        Float      site    log10 posterior odds that the site is multiallelic (depth check;
                               ≥ 0: multiallelic). P(multi) = 1/(1 + 10^(−MLOD)). Only where 2+ alleles
                               were predicted.
MULTI       Flag       site    The target carries 2 or more alleles (from TA).
TA          String     site    The alleles the target carries, comma-separated, the reference
                               included if carried (e.g. TA=A,G). At a LowRefBC site, without the
                               reference. Missing where unknown (no call).
METHOD      String     site    LINKAGE (markers in the window), DEPTH (no markers) or MARKER (marker
                               site). Only at positions with candidate alleles.
NMARK       Integer    site    SNP-marker positions within ±window/2 (positions with a METHOD).
NSTRAIN     Integer    site    Background strains with SNP markers within ±window/2.
NREADS      Integer    site    LINKAGE: reads left after the read filters (used by the EM).
MMQ         Float      site    DEPTH: mean mapping quality at the position.
MARKERSITE  Flag       site    The position is a marker site.
EXCL        Integer    site    LINKAGE, re-estimated in pass 2: called positions in the window left
                               out of the read likelihoods.
==========  =========  ======  ========================================================================

At a LowRefBC site, AF, RAF and PT keep the estimator's values; TA and GT show the override.

The header has ``##contig`` lines for every target contig (with lengths), ``##source``,
``##reference``, ``##CleanSweepCommand``, ``##CleanSweepChrom`` (the target contigs),
``##CleanSweepPrepare`` and ``##CleanSweepBAM``.

Example lines (made-up values) at a site with markers where the target carries A and G, and the
T reads come from a background strain::

   chr1 8375 . A G . PASS DP=101;BC=40,0,49,12;RD=40;AD=49;TRD=36;TAD=40;AF=0.5263;AFLO=0.42;AFHI=0.63;RAF=0.4737;MLOD=1.84;MULTI;TA=A,G;METHOD=LINKAGE;NMARK=12;NSTRAIN=2;NREADS=97 GT 1
   chr1 8375 . A T . FAIL DP=101;BC=40,0,49,12;RD=40;AD=12;TRD=36;TAD=0;AF=0;...;TA=A,G;METHOD=LINKAGE;... GT 0

The summary (``cleansweep.filter.csp``)
---------------------------------------

A :class:`cleansweep.summary.FilterSummary` saved with joblib; read it with
:func:`cleansweep.summary.load_summary` (which rejects the ``cleansweep.filter.swp`` files of
CleanSweep ≤ 1.0). It holds:

- **Provenance:** CleanSweep version, command line, date, sample name, input paths (BAM,
  reference, prepare, and the prepare format version) and every parameter value.
- **contigs:** per target contig, its length, gap length, marker sites and SNP markers.
- **coverage:** the NB (r, p, mean, variance, 2.5% and 97.5% quantiles), the median of the
  sampled gap depths, the central bounds, the numbers of sites drawn and kept, whether the fit
  converged, and the sampled depths themselves.
- **background:** the background sites (contig, position, alt allele, filtered alt depth),
  their number, the KDE bandwidth, and whether the KDE was used.
- **depth_model:** its mode (``kde``, ``target_only`` or ``unavailable``), π, the candidates it
  was estimated from, whether it converged, and the depth cut-off NB.ppf(``--depth-cutoff-quantile``).
- **counts:** mpileup alleles; marker-site alleles and positions; candidates with and without
  markers (alleles and positions); sites per METHOD; lines and calls per FILTER; calls per
  METHOD; multiallelic sites; depth-check sites and those collapsed to one allele; the two-pass
  counts (sites and candidates estimated in each pass, called positions, changed sites);
  LowRefBC sites (marker sites, candidate sites, and those where the top alt was called);
  no-call sites per method.
- **timings:** seconds for mpileup, the coverage fit, the filtered counts, the prior fit, pass
  1, pass 2 and writing.
- **warnings:** e.g. a model that could not be fitted.

cleansweep inspect
------------------

- ``cleansweep.info.json`` (``--how stats``): lines per FILTER and calls (GT 1) per FILTER; per
  METHOD, the positions, the positions with a call and the lines per FILTER; multiallelic sites
  and MLOD statistics; the nucleotide diversity π; depth summaries (DP, FDP, AD, FAD, TAD) of
  called and uncalled alleles; and, from the .csp, the NB, the background depths, the model of
  sites without markers, the depth-check, two-pass and LowRefBC counts, timings, warnings and
  parameters. The nucleotide diversity is Σ (1 − Σ_a f_a²) over the multiallelic sites, divided
  by the target's length, with f_a the fractions of the alleles in TA (AF and RAF, rescaled to
  sum to 1; equal fractions at DEPTH sites).
- ``cleansweep.allele_depths.<fmt>``: reference vs alt depth of the lines at positions with
  candidate alleles, coloured by FILTER (``--ad-by-method``: one panel per METHOD).
- ``cleansweep.query_depths.<fmt>``: the filtered depths of the gap positions drawn, with the
  fitted NB, its mean and the central bounds.
- ``cleansweep.background_depths.<fmt>``: the alt depths of the background sites with their KDE.

The prepare file (``cleansweep.prepare.swp``)
---------------------------------------------

A dictionary saved with joblib, read by :func:`cleansweep.prepare_data.load_prepare`.

**Version 2** (CleanSweep 2):

- ``format_version``: 2.
- ``contigs``: the target's contigs and their lengths, in FASTA order.
- ``markers``: one row per marker, with columns ``contig`` (target contig), ``position``
  (1-based), ``ref`` and ``alt`` (target and background bases, "." for indels),
  ``background_contig``, ``background_strain`` (the background FASTA's name without extension)
  and ``background_position``.
- ``gaps``: columns ``contig``, ``start`` and ``end`` (1-based, both included).
- ``backgrounds``: one row per background contig (``strain``, ``fasta``, ``contig``, ``length``).
- ``parameters``: ``min_identity`` and ``min_length``.
- ``chrom`` and ``snps``: the version 1 keys, for older readers.

The masks and gaps of version 2 exclude the aligned bases exactly, and are computed per contig.

**Version 1** (CleanSweep ≤ 1.0): ``snps`` (the show-snps table, with ``ref_id`` the target
contig and ``query_id`` the background contig), ``gaps`` (indexed by 1-based ``start``, with an
``end`` column; −1 is the end of the contig; no contig names) and ``chrom``. Version 1 files are
still read for single-contig targets: the gaps get the target's contig, the background strain is
the background contig, and the contig length is read from the reference FASTA. Multi-contig
version 1 files are rejected: re-run ``cleansweep prepare``.
