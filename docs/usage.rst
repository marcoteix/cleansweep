Usage
=====

Input data
----------

Before calling variants with CleanSweep, detect the strains in the plate sweep (e.g. with
StrainGE). You need:

- the plate sweep reads (FASTQ, single or paired-end);
- a reference genome (FASTA) for each detected strain.

CleanSweep calls variants for one strain at a time, the **target**; the other strains are the
**background** strains. Strains without a reference (unknown strains) are allowed: the model
accounts for them.

CleanSweep needs ``nucmer`` (MUMmer), ``bwa``, ``samtools`` and ``bcftools`` on the ``PATH``.

All in one command: ``cleansweep call``
----------------------------------------

.. code-block:: bash

   cleansweep call \
       target_strain.fa \
       --background other_strain_1.fa other_strain_2.fa \
       --reads reads_1.fq.gz reads_2.fq.gz \
       --output sample1 \
       --threads 4

``cleansweep call`` runs the three steps below, each in its own folder:

.. code-block:: text

   sample1/
       prepare/   cleansweep.reference.fa, cleansweep.prepare.swp, cleansweep.prepare.log
       align/     cleansweep.alignment.bam (+ .bai), cleansweep.align.log
       filter/    cleansweep.variants.vcf.gz (+ .tbi), cleansweep.filter.csp,
                  cleansweep.filter.log

The sample name of the VCF is the output folder's name unless ``--sample-name`` is given. With
StrainGST results, give the target's strain name instead of a FASTA, with ``--file`` (the
StrainGST result files) and ``--database`` (the folder with the strains' FASTAs). A failed step
stops the run with that step's error.

It takes every option of the three steps: ``--min-identity`` and ``--min-length`` (prepare),
``--strictness`` (align) and the filter options (see ``cleansweep filter --help``).

Step by step
------------

1. Preparing a reference
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   cleansweep prepare \
       target_strain.fa \
       --background other_strain_1.fa other_strain_2.fa \
       --output prepare/ \
       --min-identity 0.95 \
       --min-length 150

This writes ``cleansweep.reference.fa`` (the reference to align the reads to: the target's
contigs and the background contigs with the regions shared with the target cut out) and
``cleansweep.prepare.swp`` (the marker SNPs between the target and each background, and the
gaps: the regions of the target that no background aligns to). Set ``--min-length`` to about the
insert size. The target and the backgrounds may have several contigs.

2. Aligning the reads
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   cleansweep align \
       reads_1.fq.gz reads_2.fq.gz \
       --reference prepare/cleansweep.reference.fa \
       --output cleansweep.alignment.bam \
       --threads 4

``cleansweep align`` wraps ``bwa mem`` with strict penalties (see :doc:`method`), sorts the
alignments, drops unmapped reads and indexes the BAM file. Any aligner works if the BAM file is
sorted, indexed and has MD tags (``samtools calmd`` adds them).

3. Calling the target's variants
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   cleansweep filter \
       cleansweep.alignment.bam \
       prepare/cleansweep.prepare.swp \
       filter/ \
       --threads 4

``cleansweep filter`` piles up the reads with ``bcftools mpileup`` and decides which alleles the
target carries at each candidate site (see :doc:`method`). The reference defaults to
``cleansweep.reference.fa`` next to the prepare file (``--reference`` to change it). It writes:

- ``cleansweep.variants.vcf.gz``: every covered position of the target (see :doc:`outputs`).
  The target's variants are the lines with FILTER ``PASS`` or ``LowRefBC`` (GT 1):

  .. code-block:: bash

     bcftools view -f PASS,LowRefBC filter/cleansweep.variants.vcf.gz

- ``cleansweep.filter.csp``: a summary of the run, for ``cleansweep inspect``;
- ``cleansweep.filter.log``: the log (``--verbosity 2`` for progress messages).

``--threads`` is the number of worker processes (bcftools mpileup, read counting, site
estimation and VCF writing); it defaults to 1. On a laptop, 4 is a good value. With one worker,
the peak memory was 0.7 GB for a 100x benchmark sample (5 Mb genome) and 2.8 GB for the largest
1000x one; each worker process needs up to about as much. ``--variants-only`` writes only the
candidate sites, but ``cleansweep collection`` needs every position.

4. Inspecting the results
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   cleansweep inspect \
       filter/cleansweep.variants.vcf.gz \
       inspect/ \
       --cleansweep filter/cleansweep.filter.csp \
       --how all

This writes statistics (``cleansweep.info.json``) and plots: the reference vs alt allele depths
coloured by FILTER (``--ad-by-method`` for one panel per method), the target's depth of coverage
at the gaps with the fitted negative binomial, and the depth of background alleles.

5. Building a collection MSA
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After running ``cleansweep filter`` on several plate sweeps with the same target, build a
multiple sequence alignment of the target:

.. code-block:: bash

   cleansweep collection \
       sample1/filter/cleansweep.variants.vcf.gz \
       sample2/filter/cleansweep.variants.vcf.gz \
       sample3/filter/cleansweep.variants.vcf.gz \
       --output collection.fasta \
       --alpha 10 \
       --min-coverage 10

Each sample's sequence has, at each position, the IUPAC code of the alleles the target carries
(TA), or N where any line of the position has no call (GT ".") or a depth below
``--min-coverage``, or where the position is not covered. Each target contig gives one sequence of
its full length, so all samples' sequences align. VCFs of CleanSweep ≤ 1.0 are still read.

Samples that are unusually distant from all the others (their highest identity to any other
sample is below ``median - alpha × IQR``) have their private SNPs replaced by the consensus, or,
with ``--exclude``, are left out of the MSA:

.. code-block:: bash

   cleansweep collection ... --exclude --exclude-log excluded_samples.txt
