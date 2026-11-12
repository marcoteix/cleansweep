CleanSweep
==========

Finds strain-specific single nucleotide variants from plate sweep data.

A plate sweep holds a **target strain**, whose variants we want, and **background strains**.
CleanSweep aligns every read to one reference that holds the target's genome and the
background strains' genomes, with the parts of the background genomes that are shared with
the target cut out. Reads from regions that the target shares with a background strain
therefore map to the target, so an alt allele in the pileup does not tell whether the target
carries it. CleanSweep 2 decides which alleles the target carries in two ways:

- **Linkage** (sites with markers nearby). Marker SNPs, the positions where the target's
  reference differs from a background reference, tell which strain a read comes from. At a
  candidate site with markers within ±500 bp, every read is assigned to the target, a
  background strain or an unknown strain, and the target's alleles are counted among its own
  reads.
- **Allele depths** (sites without markers). The alt and reference depths of the candidate
  are compared with the target's depth of coverage and with the depth of background alleles.

It calls variants along the whole genome of the target strain, so genetic distances between
samples can be measured on a common reference (see ``cleansweep collection``).

What changed in CleanSweep 2:

- ``cleansweep filter`` takes the BAM file directly (no Pilon) and runs ``bcftools mpileup``
  itself; the target's alleles are decided by the linkage and allele-depth models above
  (:doc:`method`).
- ``cleansweep call`` runs prepare, align and filter in one command.
- A new output VCF, with one line per alt allele and the alleles the target carries at each
  site (TA), and a summary file (``.csp``) for ``cleansweep inspect`` (:doc:`outputs`).
- ``cleansweep prepare`` supports targets with several contigs (prepare format version 2).

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   usage
   method
   outputs
   api
