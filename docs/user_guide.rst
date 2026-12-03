User guide
==========

.. toctree::
   :maxdepth: 1

   installation

This guide explains each step of a CleanSweep run. See :doc:`installation` to
install CleanSweep first.

Before you start
----------------

You need:

- the sequencing reads of the plate sweep (FASTQ, single or paired-end);
- the genome of the **target strain**, the strain whose variants you want
  (FASTA);
- the genomes of the **background strains**, the other strains in the sample
  (FASTA).

Use a strain detection tool, such as StrainGST from
`StrainGE <https://strainge.readthedocs.io>`_, to find which strains are in
the sample and to pick their genomes. CleanSweep calls the variants of one
target strain at a time. To study several strains in the same sample, run
CleanSweep once per strain.

.. important::

   ``cleansweep filter`` only looks at the **first sequence** of the target
   strain's FASTA file. Put the chromosome first. Other sequences of the target
   strain, such as plasmids, are written to the output but never marked as
   variants.

Every command prints its options with ``--help``, for example
``cleansweep filter --help``.


prepare: build a reference
--------------------------

``cleansweep prepare`` builds the reference genome that reads are aligned to.
The reference contains the target genome followed by the background genomes.

Reads from regions that are the same in the target and a background strain
cannot be told apart. So ``prepare`` aligns each background genome to the
target genome with nucmer, and removes the parts of the background genomes
that match the target. It also records:

- the regions of the target genome that are not found in any background
  genome. ``cleansweep filter`` uses them to measure the depth of coverage of
  the target strain;
- the positions where the target and background genomes differ. Variants at
  these positions may come from a background strain.

**Example**

.. code-block:: bash

   cleansweep prepare target.fa \
       --background other1.fa other2.fa \
       --output prepare \
       --min-identity 0.95 \
       --min-length 150

If you used StrainGST, ``prepare`` can find the genomes for you. Give the name
of the target strain (as written in the StrainGST reports), the StrainGST
reports, and the folder with the StrainGST genomes. ``prepare`` looks for a
file named ``<strain>.fa`` in that folder (and its subfolders) for each strain:

.. code-block:: bash

   cleansweep prepare Esch_coli_ST131 \
       --file sample.chrom1.strains.tsv sample.chrom2.strains.tsv \
       --database straingst_genomes/ \
       --output prepare

A match is removed if it passes both ``--min-identity`` and ``--min-length``.
FASTA files may be gzip-compressed. If you have no background genomes, leave
out ``--background``.

**Outputs** (in the ``--output`` folder)

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - Contents
   * - ``cleansweep.reference.fa``
     - Reference for ``cleansweep align`` and Pilon.
   * - ``cleansweep.prepare.swp``
     - Information needed by ``cleansweep filter``.
   * - ``cleansweep.prepare.log``
     - Log file.

**Options**

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Option
     - Default
     - Description
   * - ``reference``
     - required
     - FASTA file of the target strain. With ``--file``, the name of the
       target strain instead.
   * - ``--background``, ``-b``
     - none
     - FASTA files of the background strains.
   * - ``--output``, ``-o``
     - required
     - Output folder.
   * - ``--file``, ``-f``
     - none
     - StrainGST strain reports (TSV). If set, the genomes are found in
       ``--database``, and ``reference`` is the name of the target strain.
   * - ``--database``, ``-db``
     - none
     - Folder with the StrainGST genomes. Required with ``--file``.
   * - ``--tmp``, ``-t``
     - ``<output>/tmp``
     - Folder for temporary files.
   * - ``--keep-tmp``, ``-k``
     - off
     - Keep the temporary files.
   * - ``--min-identity``, ``-mi``
     - 0.95
     - Remove matches with at least this identity (0 to 1).
   * - ``--min-length``, ``-ml``
     - 150
     - Remove matches at least this long, in base pairs. We recommend the
       insert size of your library.
   * - ``--verbosity``, ``-V``
     - 1
     - How much to log: 0 (errors only) to 4 (everything).


align: align the reads
----------------------

``cleansweep align`` aligns the reads to the reference from ``prepare`` with
BWA MEM, then sorts and indexes the alignment with samtools. The alignment is
strict, so reads from a background strain are less likely to align to the
target genome. The reference is indexed with ``bwa index`` before each
alignment.

**Example**

.. code-block:: bash

   cleansweep align reads_1.fq.gz reads_2.fq.gz \
       --reference prepare/cleansweep.reference.fa \
       --output alignment.bam \
       --threads 4

**Outputs**: the sorted alignment (``--output``) and its index
(``<output>.bai``).

**Options**

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Option
     - Default
     - Description
   * - ``reads``
     - required
     - FASTQ file(s) of the plate sweep: one file for single-end reads, two
       for paired-end reads.
   * - ``--reference``, ``-r``
     - required
     - ``cleansweep.reference.fa`` from ``cleansweep prepare``.
   * - ``--output``, ``-o``
     - ``alignment.bam``
     - Output BAM file.
   * - ``--strictness``, ``-s``
     - 6
     - How strict the alignment is. The BWA MEM penalties for mismatches,
       gaps, clipping and unpaired reads are multiplied by this number.
   * - ``--threads``, ``-t``
     - 1
     - Number of threads.


Call variants with Pilon
------------------------

Call variants with `Pilon <https://github.com/broadinstitute/pilon>`_, using
the reference from ``prepare`` and the alignment from ``align``. Then compress
and index the VCF file with bcftools, as ``cleansweep filter`` needs an
indexed VCF:

.. code-block:: bash

   pilon --genome prepare/cleansweep.reference.fa --frags alignment.bam \
       --output sample --outdir pilon \
       --changes --vcf --fix bases --nostrays --duplicates
   bcftools view pilon/sample.vcf -O z -o pilon/sample.vcf.gz
   bcftools index pilon/sample.vcf.gz

Pilon writes every position of the reference to the VCF. CleanSweep uses the
number of reads supporting each base (the ``BC`` field) to filter variants.


filter: find the variants of the target strain
----------------------------------------------

Pilon reports the variants of all the strains in the sample. ``cleansweep
filter`` decides which of them belong to the target strain.

It first measures how many reads cover the target strain, using the regions of
the target genome that no background strain shares. Then, for each candidate
variant, it checks whether the number of reads with the alternative allele
matches that depth of coverage. A variant of the target strain should be
covered by about as many reads as the rest of the target genome. A variant of a
background strain usually is not.

There are two methods:

- ``mixture`` (default) also learns from the candidate variants how much the
  depth of coverage varies, using MCMC sampling. It is slower, but works better
  when the depth of coverage varies a lot.
- ``fast`` only uses the regions unique to the target strain. It takes
  seconds.

**Example**

.. code-block:: bash

   cleansweep filter pilon/sample.vcf.gz prepare/cleansweep.prepare.swp filter \
       --threads 4

**Outputs** (in the output folder)

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - Contents
   * - ``cleansweep.variants.vcf``
     - The results, for every position of the target genome (or only the
       candidate variants, with ``--variants``).
   * - ``cleansweep.filter.swp``
     - Information about the filter, for ``cleansweep inspect``.
   * - ``cleansweep.posterior.swp``
     - Results of the MCMC sampling (``mixture`` method only).
   * - ``cleansweep.filter.log``
     - Log file.
   * - ``tmp/``
     - Temporary files.

**The output VCF**

The ``FILTER`` column has the result for each position:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - FILTER
     - Meaning
   * - ``PASS``
     - A variant of the target strain.
   * - ``FAIL``
     - Not a variant of the target strain. This includes positions with no
       alternative allele.
   * - ``LowAltBC``
     - Too few reads with the alternative allele (``--min-alt-bc``).
   * - ``RefVar``
     - The target and a background genome differ at this position, so the
       alternative allele may come from a background strain.
   * - ``LowCov``
     - Too few reads at this position (``--min-depth``).

Variants with fewer than ``--min-ref-bc`` reads supporting the reference
allele are marked ``PASS``, unless they are ``LowCov``.

The genotype (``GT``) is ``1`` for ``PASS`` variants and ``0`` otherwise. The
``INFO`` column adds these fields:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - INFO
     - Meaning
   * - ``CSP``
     - CleanSweep score. Higher values mean more evidence that the variant
       belongs to the target strain. ``.`` if the position was not scored.
   * - ``RD``
     - Number of reads with the reference allele.
   * - ``AD``
     - Number of reads with the reference and the alternative allele, in that
       order (for example ``12,30``).
   * - ``PILON``
     - The ``FILTER`` value given by Pilon.
   * - ``BC``
     - Number of reads with A, C, G and T (from Pilon).

**Options**

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Option
     - Default
     - Description
   * - ``input``
     - required
     - VCF file from Pilon, compressed and indexed.
   * - ``prepare``
     - required
     - ``cleansweep.prepare.swp`` from ``cleansweep prepare``.
   * - ``output``
     - required
     - Output folder.
   * - ``--variants``
     - off
     - Only write candidate variants, instead of every position.
   * - ``--method``, ``-m``
     - ``mixture``
     - ``mixture`` or ``fast`` (see above).
   * - ``--min-depth``, ``-dp``
     - 5
     - Positions covered by fewer reads are ``LowCov``. They are also left
       out when measuring the depth of coverage of the target strain.
   * - ``--min-alt-bc``, ``-a``
     - 10
     - Variants with fewer reads supporting the alternative allele are
       ``LowAltBC``.
   * - ``--min-ref-bc``, ``-r``
     - 10
     - Variants with fewer reads supporting the reference allele are
       ``PASS``.
   * - ``--n-coverage-sites``, ``-Nc``
     - 100000
     - Number of positions used to measure the depth of coverage of the
       target strain.
   * - ``--downsample``, ``-d``
     - 500
     - ``mixture`` only. Number of candidate variants used for MCMC sampling.
       A value up to 1 is a fraction of the candidates instead.
   * - ``--max-overdispersion``, ``-v``
     - 0.7
     - ``mixture`` only. Limits how much the depth of coverage of the target
       strain may vary, between 0.5 (least) and 1 (most).
   * - ``--overdispersion-bias``, ``-ob``
     - 1
     - ``mixture`` only. Strength of the prior belief about how much the depth
       of coverage varies. Higher values pull the estimate towards the middle
       of the allowed range.
   * - ``--n-chains``, ``-nc``
     - 5
     - ``mixture`` only. Number of MCMC chains.
   * - ``--n-draws``, ``-nd``
     - 10000
     - ``mixture`` only. Number of MCMC samples per chain.
   * - ``--n-burnin``, ``-nb``
     - 1000
     - ``mixture`` only. Number of MCMC samples discarded at the start of each
       chain.
   * - ``--threads``, ``-t``
     - 1
     - ``mixture`` only. Number of threads for MCMC sampling.
   * - ``--engine``, ``-e``
     - ``pymc``
     - ``mixture`` only. MCMC sampler: ``pymc``, ``numpyro`` or ``nutpie``.
       ``numpyro`` and ``nutpie`` must be installed separately.
   * - ``--seed``, ``-s``
     - 23
     - Random seed. Runs with the same seed give the same results.
   * - ``--verbosity``, ``-V``
     - 1
     - How much to log: 0 (errors only) to 4 (everything).


inspect: summarize the results
------------------------------

``cleansweep inspect`` describes the results of ``cleansweep filter`` with
statistics and plots.

**Example**

.. code-block:: bash

   cleansweep inspect filter/cleansweep.variants.vcf inspect \
       --cleansweep filter/cleansweep.filter.swp \
       --how all --fig-format png pdf

**Outputs** (in the output folder)

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - File
     - Contents
   * - ``cleansweep.info.json``
     - Statistics (``--how stats``): number of positions per ``FILTER``
       value, depth of coverage of passing and excluded positions, the
       estimated depth of coverage of the target strain, and the filter
       settings.
   * - ``cleansweep.allele_depths.<format>``
     - Plot of the number of reads with the reference and alternative alleles
       for each variant, colored by ``FILTER`` (``--how allele-depths``).
   * - ``cleansweep.query_depths.<format>``
     - Histogram of the depth of coverage in the regions unique to the target
       strain, with the estimated depth of coverage (``--how query-depths``).

**Options**

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Option
     - Default
     - Description
   * - ``input``
     - required
     - ``cleansweep.variants.vcf`` from ``cleansweep filter``.
   * - ``output``
     - required
     - Output folder.
   * - ``--cleansweep``, ``-c``
     - none
     - ``cleansweep.filter.swp`` from ``cleansweep filter``. Required for
       ``stats``, ``query-depths`` and ``all``.
   * - ``--how``
     - ``stats``
     - What to create: ``stats``, ``allele-depths``, ``query-depths``, or
       ``all``. Several values are allowed.
   * - ``--fig-format``, ``-f``
     - ``png``
     - Figure formats: ``png``, ``pdf``, ``eps`` and/or ``svg``.
   * - ``--ad-width``, ``-adw``
     - 6
     - Width of the allele depths plot, in inches.
   * - ``--ad-height``, ``-adh``
     - 5
     - Height of the allele depths plot, in inches.
   * - ``--ad-log``, ``-adl``
     - off
     - Use log scales in the allele depths plot.
   * - ``--qd-width``, ``-qdw``
     - 6
     - Width of the depth of coverage plot, in inches.
   * - ``--qd-height``, ``-qdh``
     - 5
     - Height of the depth of coverage plot, in inches.
   * - ``--qd-log``, ``-qdl``
     - off
     - Use a log scale in the depth of coverage plot.
   * - ``--qd-bins``, ``-qdb``
     - 10
     - Number of bins in the depth of coverage plot.


collection: combine many samples
--------------------------------

After running ``cleansweep filter`` on several samples with the same target
strain, ``cleansweep collection`` combines the results into a multiple
sequence alignment (FASTA). Each sample becomes one sequence:

- ``PASS`` variants take the alternative base;
- other positions take the reference base;
- positions with fewer than ``--min-coverage`` reads, indels and positions
  with more than one alternative allele become ``N``.

**Naming samples**

Each sequence is named after its VCF file name, without the extension. For
example, ``sample1.vcf`` and ``sample1.vcf.gz`` both become ``sample1``.
Sample names must be different, otherwise
``collection`` stops with an error. As ``filter`` always writes
``cleansweep.variants.vcf``, link or copy each file to a name of its own
first:

.. code-block:: bash

   mkdir vcfs
   for sample in sample1 sample2 sample3; do
       ln -s "$PWD/$sample/filter/cleansweep.variants.vcf" "vcfs/$sample.vcf"
   done

**Example**

.. code-block:: bash

   cleansweep collection vcfs/*.vcf \
       --reference prepare/cleansweep.reference.fa \
       --output collection.fasta \
       --n-threads 4

Use ``--reference`` with the ``cleansweep.reference.fa`` used for variant
calling. It makes ``collection`` much faster and lighter on memory, which
matters for hundreds of samples. With ``--reference``, positions missing from a
VCF take the reference base. Without it, they become ``N``. Both give the same
result for VCFs written by ``cleansweep filter`` without ``--variants``.

**Divergent samples**

Sometimes ``filter`` keeps variants from a background strain. Such a sample
looks unusually different from all the others. ``collection`` finds these
samples as follows:

1. For each sample, find its highest identity to any other sample.
2. A sample is divergent if that value is below
   *median - alpha × IQR* of all samples, where *IQR* is the interquartile
   range and *alpha* is ``--alpha``.
3. In divergent samples, variants found in no other sample are replaced by the
   most common base of the other samples. With ``--exclude``, divergent
   samples are removed from the alignment instead.

Larger ``--alpha`` values flag fewer samples.

**Outputs**: the alignment (``--output``) and, with ``--exclude-log``, a text
file with the names of the removed samples, one per line.

**Options**

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Option
     - Default
     - Description
   * - ``input``
     - required
     - VCF files from ``cleansweep filter``, one per sample, with different
       file names.
   * - ``--output``, ``-o``
     - required
     - Output FASTA file.
   * - ``--reference``, ``-r``
     - none
     - ``cleansweep.reference.fa`` used for variant calling (may be
       gzip-compressed). Recommended.
   * - ``--min-coverage``, ``-c``
     - 10
     - Positions with fewer reads become ``N``.
   * - ``--alpha``, ``-a``
     - 10
     - How different a sample must be to count as divergent. Must be above 0.
   * - ``--exclude``
     - off
     - Remove divergent samples, instead of removing their unique variants.
   * - ``--exclude-log``
     - none
     - Write the names of the removed samples to this file. Requires
       ``--exclude``.
   * - ``--n-threads``, ``-t``
     - 1
     - Number of threads.
