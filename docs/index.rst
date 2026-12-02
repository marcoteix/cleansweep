CleanSweep
==========

CleanSweep finds the single nucleotide variants (SNVs) of one bacterial strain
using sequencing data from a **plate sweep**: a sample that contains several
strains, such as all the colonies scraped from a culture plate.

When reads from several strains are aligned to one reference genome, a variant
caller reports the differences of all the strains together. CleanSweep picks
out the variants that belong to the strain you are interested in (the *target
strain*) and removes those that come from the other strains in the sample (the
*background strains*). It relies on a simple idea: all the alleles of the
target strain should be covered by a similar number of reads.

CleanSweep reports every position of the target genome, not only the variants.
This means that results from many samples share the same reference and can be
compared directly.

Use cases
---------

- Call the variants of a strain in a plate sweep without isolating colonies.
- Follow a strain across many samples (for example, patients or time points)
  and measure how similar the samples are.
- Build a multiple sequence alignment of a strain across samples for
  phylogenetic or transmission analyses.

How it works
------------

A CleanSweep run has five steps. Each step is a command, except variant
calling, which uses `Pilon <https://github.com/broadinstitute/pilon>`_.

1. ``cleansweep prepare`` builds a reference with the genomes of the target
   and background strains. Regions of the background genomes that are also
   in the target genome are removed.
2. ``cleansweep align`` aligns the reads to that reference.
3. Pilon calls variants.
4. ``cleansweep filter`` decides which variants belong to the target strain.
5. ``cleansweep inspect`` summarizes the results and draws plots.

With results from several samples, ``cleansweep collection`` builds a multiple
sequence alignment.

Quick start
-----------

You need the reads of the plate sweep and the genomes (FASTA) of the strains
it contains. A strain detection tool such as
`StrainGE <https://strainge.readthedocs.io>`_ can tell you which strains are
present.

.. code-block:: bash

   # 1. Build the reference
   cleansweep prepare target.fa --background other1.fa other2.fa --output prepare

   # 2. Align the reads
   cleansweep align reads_1.fq.gz reads_2.fq.gz \
       --reference prepare/cleansweep.reference.fa \
       --output alignment.bam --threads 4

   # 3. Call variants with Pilon, then compress and index the VCF
   pilon --genome prepare/cleansweep.reference.fa --frags alignment.bam \
       --output sample --outdir pilon \
       --changes --vcf --fix bases --nostrays --duplicates
   bcftools view pilon/sample.vcf -O z -o pilon/sample.vcf.gz
   bcftools index pilon/sample.vcf.gz

   # 4. Keep the variants of the target strain
   cleansweep filter pilon/sample.vcf.gz prepare/cleansweep.prepare.swp filter --threads 4

   # 5. Summarize the results
   cleansweep inspect filter/cleansweep.variants.vcf inspect \
       --cleansweep filter/cleansweep.filter.swp --how all

Variants of the target strain have ``PASS`` in the ``FILTER`` column of
``filter/cleansweep.variants.vcf``. The :doc:`user_guide` explains each step.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   user_guide
   api
