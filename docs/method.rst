How CleanSweep calls variants
=============================

This page explains how ``cleansweep filter`` decides which alleles the target strain carries.

Terms
-----

Target strain
   The strain whose variants are called.
Background strains
   The other strains in the plate sweep that have a reference genome.
Unknown strain
   A background strain without a reference.
Marker
   A difference between the target's reference and a background reference, found by nucmer
   (``show-snps``). A **SNP marker** has a base on both sides; indel markers have "." on one side.
   Only SNP markers are used to tell which strain a read comes from.
Marker site
   A position of the target with any marker. The target is taken to carry the reference allele
   there, and its alt alleles to come from background strains (FILTER ``RefVar``).
Gap
   A region of the target that no background reference aligns to (identity ≥ ``--min-identity``,
   length ≥ ``--min-length``). Only the target's reads should map there, so the gaps give the
   target's depth of coverage.
Candidate
   An alt allele with at least ``--min-alt-bc`` (10) reads in the mpileup VCF, at a position that
   is not a marker site. A position with candidates is a **candidate site**.
Window
   The positions within ±``--window``/2 (500 bp) of a site.
With or without markers
   Whether a site has at least one SNP marker in its window.
Read
   A read pair: the two mates share a read name and are treated as one read.

Overview
--------

1. **Candidates.** ``bcftools mpileup`` gives the allele depths at every position of the
   target. Alt alleles with at least ``--min-alt-bc`` reads are candidates, or are attributed to
   background strains at marker sites.
2. **The target's depth of coverage.** A negative binomial (NB) is fitted to the depths at the
   gaps.
3. **Sites with markers (LINKAGE).** The reads are assigned to their source with an EM
   algorithm, and the target's alleles are counted among the reads assigned to it. A
   prediction of two or more alleles is checked against the target's depth of coverage.
4. **Sites without markers (DEPTH).** The candidate's depths decide whether the target carries
   the alt or the reference allele.
5. **Two passes.** The target's own variants near a site are left out of its read likelihoods.
6. **Calls.** The FILTER and GT of each line, with the LowRefBC rule.

Candidates: bcftools mpileup
----------------------------

``cleansweep filter`` runs ``bcftools mpileup`` on the target's contigs (in ``--threads`` regions
at once) with options chosen to count the same reads as the estimator:

================================  ======================================================================
Option                            Why
================================  ======================================================================
``--min-BQ 13``                   The estimator's base-quality cut-off. Counting bases of quality below
                                  13 gave many G>T / C>A error candidates at 1000x.
``--min-MQ 0``                    Every read is counted; ambiguous reads are handled by the estimator.
``--no-BAQ``                      BAQ lowers base qualities in stretches with many mismatches, which is
                                  where background reads differ from the target.
``--count-orphans``               With competitive alignment, a background read whose mate maps to the
                                  background's own contig is not properly paired.
``--skip-any-set``                The alignments the estimator skips (unmapped, secondary, QC-fail,
                                  duplicate and supplementary; bcftools keeps supplementary alignments
                                  by default).
``--max-depth 1000000``           The default (250) subsamples reads at 1000x.
``--annotate FORMAT/AD,DP``       Allele depths and total depth; overlapping mates count once.
================================  ======================================================================

Three depths are reported at each site, and are kept apart:

- **Total depth** (DP, RD, AD, BC): the mpileup counts. They pick the candidates and drive the
  LowCov and LowRefBC rules.
- **Filtered depth** (FDP, FRD, FAD): the reads the estimator would use at the position. A read
  is used if it has a base of quality ≥ ``--min-base-quality`` at the position, all its
  alignments that give it bases in the window have a mapping quality ≥
  ``--min-mapping-quality``, and those alignments have at most ``--max-soft-clipped``
  soft-clipped bases in total. The gap fit, the background depths and the DEPTH model all use
  filtered depths, so they are on the same scale.
- **Target depth** (TRD, TAD): at LINKAGE sites, the reads assigned to the target.

The target's depth of coverage
------------------------------

``--n-coverage-sites`` (10,000) gap positions are drawn at random, and their filtered depths are
counted. Unknown background strains can map to the gaps and inflate their depths, so only the
**central depths** are used: those from ⌈0.5 m⌉ to ⌊1.5 m⌋, where m is their median
(``--coverage-lower``, ``--coverage-upper``). The NB is fitted to the central depths as a
**truncated** NB, so leaving the tails out does not make it narrower:

.. math::

   P(k \mid l \le k \le u) = \frac{\mathrm{NB}(k; r, p)}{\sum_{j=l}^{u} \mathrm{NB}(j; r, p)}

One NB is fitted over all the target's contigs. If the target has no gaps, or their median
depth is 0, the run stops with an error.

Sites with markers (LINKAGE)
----------------------------

**Reads.** The reads with a good base at the site are collected with all their bases in the
window, and the read filters above are applied.

**Read likelihoods.** Each read's log-likelihood is computed under each source, from its bases
in the window (the site itself is left out). With ε = 10^(−Q/10) the error probability of a base
b at a position whose reference base is R:

- target: identical to its reference, P = 1 − ε if b = R, else ε/3;
- background strain s: identical to the reference except at its own SNP markers, where it
  carries the marker's alt base;
- unknown strain: differs from the reference at each position with probability δ
  (``--unknown-divergence``, 0.002):
  P(b = R) = (1 − δ)(1 − ε) + δε/3, and
  P(b = a given other base) = (1 − δ)ε/3 + (δ/3)(1 − ε) + 2(δ/3)(ε/3).

Indel markers are ignored: a strain whose only nearby markers are indels would have the
target's likelihood for every read.

**EM.** Each source s contributes Poisson(λ_s) reads. The target's depth follows the fitted
NB(r, p), i.e. λ_target ~ Gamma(r, p/(1 − p)). The EM maximizes

.. math::

   \sum_{\text{reads}} \log \sum_s \lambda_s L(\text{read} \mid s) - \sum_s \lambda_s
   + (r - 1)\log\lambda_{\text{target}} - \frac{p}{1-p}\lambda_{\text{target}}

E-step: P(s | read) ∝ λ_s L(read | s). M-step: λ_s = n_s (the expected reads of s), except
λ_target = (1 − p) max(n_target + r − 1, 0), a weighted average of the reads and the NB's mode.
In the joint EM (``--joint-em``, on), each source also has allele fractions θ_s at the site,
and a read's likelihood is multiplied by Σ_k θ_s(k) P(base | k).

**Allele fractions.** The reads whose most likely source is the target (``--base-count-kind
hard``) are counted per base, and the allele fractions follow a Dirichlet–multinomial posterior
with a uniform prior: α_k = count_k + 1, mode = count_k / n (AF, RAF), and a 95% credible
interval from the Beta(α_k, Σα − α_k) marginal (AFLO, AFHI). The target carries the alleles
with a fraction of at least ``--min-af`` (0.1) and at least ``--min-allele-reads`` (2) reads.

**Depth check.** Background reads that are identical to the target within the window can be
assigned to the target, which then seems to carry the background allele too. Where k ≥ 2
alleles are predicted, two hypotheses are compared under the NB, with n the reads assigned to
the target and n_a those with allele a:

.. math::

   P(\text{multi} \mid \text{depths}) =
   \frac{\pi_m \mathrm{NB}(n)}{\pi_m \mathrm{NB}(n) + (1 - \pi_m)\frac{1}{k}\sum_a \mathrm{NB}(n_a)}

with π_m = ``--multiallelic-prior`` (0.5). If it is below 0.5, the target keeps only the
predicted allele with the largest NB(n_a). MLOD is the log10 posterior odds,
(log joint_multi − log joint_single)/ln 10: MLOD ≥ 0 means multiallelic, and
P = 1/(1 + 10^(−MLOD)). The depth check can be turned off with ``--no-depth-check``.

Sites without markers (DEPTH)
-----------------------------

Without markers, the reads cannot be assigned to strains. Each candidate alt is decided from its
filtered depths, under two hypotheses:

.. math::

   \log L(\text{target}) &= \log \mathrm{NB}(\text{alt depth}) + \log \mathrm{KDE}(\text{ref depth}) \\
   \log L(\text{background}) &= \log \mathrm{NB}(\text{ref depth}) + \log \mathrm{KDE}(\text{alt depth})

The KDE (Gaussian, Scott's bandwidth) describes the depth of background alleles: it is fitted to
the filtered alt depths at ``--background-sites`` (2000) marker sites, drawn in 5 kb blocks so
that counting them reads few parts of the BAM file. A hypothesis is ruled out if the depth it
gives the target is below NB.ppf(``--depth-cutoff-quantile``) (0.1). The posterior is

.. math::

   P(\text{target} \mid \text{depths}) =
   \frac{\pi L(\text{target})}{\pi L(\text{target}) + (1 - \pi) L(\text{background})}

where π, the prior probability that a candidate without markers is the target's, is estimated
by EM from every candidate without markers of the sample (PT is the posterior; AF is 0 or 1).
The target carries the alts with P ≥ 0.5 and at least ``--min-allele-reads`` reads, or else the
reference allele.

There is no call (FILTER ``LowMQ``) where the mean mapping quality at the site is below
``--min-mean-mapping-quality`` (10): the reads then map equally well elsewhere (e.g. repeats).
There is no call (``NoCall``) where a depth fits neither hypothesis.

If prepare was run with the target's reference only, there are no marker sites, and the KDE term
is left out: log L(target) = log NB(alt depth) and log L(background) = log NB(ref depth). If there
are background references but fewer than two background sites, the KDE cannot be fitted and the
candidates without markers get no call (a warning is written to the log and the .csp).

Two passes
----------

The read likelihoods model the target as identical to its reference, so a target read that
covers another variant of the target looks like a background read. The target's variants are
not known in advance, so the sites are estimated twice (``--exclude-called-variants``, on): the
positions called in the first pass are left out of the read likelihoods of the LINKAGE sites
within their window in the second pass (EXCL).

Calls: FILTER and GT
--------------------

Each line of the VCF gets a FILTER value, assigned in this order (see :doc:`outputs`):

1. ``LowCov`` (GT .): total depth below ``--min-depth`` (10).
2. ``LowRefBC`` (GT 1): the alt is called and fewer than ``--min-ref-bc`` (20) reads carry the
   reference allele. At such a site (with at least one candidate or marker-site alt), the
   target is taken not to carry the reference allele: the alleles called are the predicted
   alleles minus the reference; if that leaves none (including sites without an estimate and
   marker sites), the alt with the most reads is called (ties: A, C, G, T order). The other alt
   lines keep their FILTER and get GT 0.
   ``PASS`` (GT 1): the alt is called otherwise.
3. ``RefVar`` (GT 0): marker site.
4. ``LowAltBC`` (GT 0): positions without candidates (fewer than ``--min-alt-bc`` alt reads).
5. ``LowMQ`` / ``NoCall`` (GT .): no estimate.
6. ``FAIL`` (GT 0): evaluated; the target does not carry the alt.

Parameters: what to change, and what not
----------------------------------------

The defaults are those of the benchmark below. Only these settings were compared directly in
experiments: the mpileup settings, ``--min-alt-bc`` (5 and 10 gave the same recall; 2 gives
hundreds of thousands of error candidates at 1000x), the robust coverage fit, the filtered
depths, the depth check, the background-site sample and the two passes. The other values were
set earlier; treat them as defaults, not tuned optima.

- ``--threads``: worker processes; defaults to 1. Use 4 on a laptop.
- ``--n-coverage-sites``: 10,000 is enough for a stable fit; the benchmark used 100,000.
- ``--min-ref-bc`` and ``--min-depth``: the LowRefBC and LowCov rules (20 and 10).
- ``--depth-cutoff-quantile`` (0.1): see the known weaknesses.
- ``--unknown-divergence`` (0.002): keep as validated.

Known weaknesses
----------------

- **False positives at sites with markers.** About 97% of the false positives in the benchmark
  were background reads assigned to the target: within the window those background strains
  are identical to the target, so the markers cannot separate them. The depth check removes
  some of them.
- **Candidates without markers.** ``--depth-cutoff-quantile 0.1`` rules a hypothesis out when it
  gives the target fewer reads than the 10% quantile of its NB. The NB is narrow, so the cut-off
  is about 0.85× the mean depth; it caused most false negatives at candidates without markers.
- **Multiallelic sites without markers.** The depth model assumes that the target carries one
  allele per candidate, so multiallelic sites without markers are missed.
- **Multiallelic sites with markers.** Recall is lower than for single alleles (0.74 for the alt
  alleles of multiallelic sites in the benchmark).

Benchmark
---------

On 10 simulated plate sweeps (6 at 100x and 4 at 1000x target coverage), scored at up to 1000
random candidate sites per sample, the method reached a per-sample mean variant F1 of 0.949
(precision 0.951, recall 0.949), against 0.784 for CleanSweep 1 at the same sites; pooled F1 was
0.971 at sites with markers and 0.895 at sites without. For the alt alleles of multiallelic
sites, precision was 1.000 and recall 0.742.

Alignment settings
------------------

The method relies on competitive alignment: reads from background-specific regions must map to
the background contigs, and reads from shared regions must map to the target with the
background alleles at the marker sites. The benchmark BAM files were aligned with
``bwa mem -O 36 -E 36 -L 40 -U 54 -B 24`` (no ``-a``), sorted, filtered with ``samtools view -F 4``
and indexed. ``cleansweep align`` uses ``bwa mem -B 4s -O 6s -E s -L 5s -U 9s -a`` with
``--strictness`` s = 6 (``-B 24 -O 36 -E 6 -L 30 -U 54 -a``); these defaults were kept. The BAM
file needs MD tags (bwa writes them; otherwise use ``samtools calmd``).
