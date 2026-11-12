# CleanSweep

[![Tests](https://img.shields.io/github/actions/workflow/status/marcoteix/cleansweep/tests.yml?branch=main&label=tests)](https://github.com/marcoteix/cleansweep/actions/workflows/tests.yml)
[![Coverage](https://img.shields.io/codecov/c/github/marcoteix/cleansweep?label=coverage)](https://codecov.io/gh/marcoteix/cleansweep)

Finds strain-specific single nucleotide variants from plate sweep data.

A plate sweep holds a target strain, whose variants we want, and background strains. CleanSweep aligns all reads to one reference made of the target's genome and the background genomes with the regions they share with the target cut out, so reads from shared regions map to the target. CleanSweep 2 then decides which alleles the target carries:

- **With markers nearby.** Marker SNPs (where the target's reference differs from a background reference) tell which strain a read comes from. At a candidate with markers within ±500 bp, every read is assigned to the target, a background strain or an unknown strain with an EM algorithm, and the target's alleles are counted among its own reads.
- **Without markers.** The candidate's allele depths are compared with the target's depth of coverage (a negative binomial fitted at the regions only the target covers) and with the depth of background alleles.

It calls variants along the whole genome of the target, so genetic distances can be measured on a common reference across samples. See the documentation (`docs/`) for the method and every output field.

## Installation

CleanSweep needs Python 3.12 and `nucmer` (MUMmer), `bwa`, `samtools` and `bcftools` on the `PATH`. The conda environment in `environment-ci.yml` has everything; then:

```
pip install .
```

## Usage

### Input data

Before calling variants with CleanSweep, detect the strains in the plate sweep (we recommend StrainGE). You need:

- FASTQ files with the plate sweep reads.
- A reference genome (FASTA) for each strain detected in the plate sweep.

CleanSweep calls variants for one strain at a time, the target; the other strains are the background strains.

### All in one command

```
cleansweep call \
    target_strain.fa \
    --background other_strain_1.fa other_strain_2.fa \
    --reads reads_1.fq.gz reads_2.fq.gz \
    --output sample1 \
    --threads 4
```

This runs the three steps below and writes their outputs to `sample1/prepare/`, `sample1/align/` and `sample1/filter/`. With StrainGST results, give the target's strain name with `--file` and `--database` instead of FASTAs.

### Preparing a reference for alignment

```
cleansweep prepare \
    target_strain.fa \
    --background other_strain_1.fa other_strain_2.fa other_strain_3.fa \
    --output prepare/ \
    --min-identity 0.95 \
    --min-length 150
```

We recommend setting `--min-length` to the insert size. This writes `cleansweep.reference.fa` (the reference to align the reads to) and `cleansweep.prepare.swp` (the marker SNPs and the gaps, in prepare format version 2). The target may have several contigs.

### Aligning plate sweep reads

The alignment should be strict, so `cleansweep align` wraps BWA MEM with high mismatch, clip, open, and extend penalties:

```
cleansweep align \
    reads1.fq \
    reads2.fq \
    --reference prepare/cleansweep.reference.fa \
    --output cleansweep.alignment.bam
```

### Calling the target's variants

```
cleansweep filter \
    cleansweep.alignment.bam \
    prepare/cleansweep.prepare.swp \
    filter/ \
    --threads 4
```

`cleansweep filter` runs `bcftools mpileup` on the BAM file and decides which alleles the target carries at each candidate. It writes:

- **cleansweep.variants.vcf.gz**: every covered position of the target, one line per alt allele. The target's variants are the lines with FILTER `PASS` or `LowRefBC` (GT 1); the `TA` field lists the alleles the target carries at each site, and `MULTI` flags sites where it carries two or more.
- **cleansweep.filter.csp**: a summary of the run (fitted models, counts, timings, parameters), for `cleansweep inspect`.
- **cleansweep.filter.log**: the log.

```
bcftools view -f PASS,LowRefBC filter/cleansweep.variants.vcf.gz
```

`--threads` sets the number of worker processes (default 1); 4 is a good value on a laptop. See `cleansweep filter --help` for the model options.

### Inspecting the results

```
cleansweep inspect \
    filter/cleansweep.variants.vcf.gz \
    inspect/ \
    --cleansweep filter/cleansweep.filter.csp \
    --how all
```

This writes statistics (`cleansweep.info.json`) and plots of the allele depths, the target's depth of coverage and the depth of background alleles.

### Further filtering for a collection of samples

If you have run `cleansweep filter` on multiple plate sweeps targeting the same strain, you can build a multiple sequence alignment (MSA) in FASTA format with `cleansweep collection`. This step converts each per-sample VCF to a nucleotide sequence, detects samples that are unexpectedly dissimilar from all others — likely indicating insufficient filtering by `cleansweep filter` — and either removes their sample-private SNPs or excludes them from the MSA entirely.

```
cleansweep collection \
    sample1/filter/cleansweep.variants.vcf.gz \
    sample2/filter/cleansweep.variants.vcf.gz \
    sample3/filter/cleansweep.variants.vcf.gz \
    --output collection.fasta \
    --alpha 10 \
    --min-coverage 10
```

**How the outlier filter works:**

1. Each per-sample VCF is converted to the target's sequence: at each position, the IUPAC code of the alleles the target carries (the `TA` field), or `N` where a line of the position has no call (GT `.`), a depth below `--min-coverage`, or no reads. Each target contig gives one sequence of its full length. VCFs of CleanSweep ≤ 1.0 are still read.
2. For each sample, CleanSweep computes the maximum ANI to any other sample in the dataset, producing one value per sample.
3. The median and interquartile range (IQR) of these per-sample maximum ANIs are computed.
4. Any sample whose maximum ANI falls below `median - alpha × IQR` is flagged as a divergent outlier.
5. By default, flagged samples are cleaned in place: their sample-private SNPs (positions differing from all other samples) are replaced with the per-site consensus base of the remaining samples.

`--alpha` controls how aggressively outliers are detected. Larger values (default: 10) are more permissive and only flag extreme outliers; smaller values flag more samples.

**Excluding outlier samples instead of cleaning them**

Use `--exclude` to remove flagged samples from the MSA entirely rather than cleaning them:

```
cleansweep collection \
    sample1/filter/cleansweep.variants.vcf.gz \
    sample2/filter/cleansweep.variants.vcf.gz \
    sample3/filter/cleansweep.variants.vcf.gz \
    --output collection.fasta \
    --alpha 10 \
    --exclude
```

When `--exclude` is set, flagged samples are dropped from the output FASTA. Samples that are not flagged are unaffected.

To record which samples were excluded, pass a file path to `--exclude-log`:

```
cleansweep collection \
    sample1/filter/cleansweep.variants.vcf.gz \
    sample2/filter/cleansweep.variants.vcf.gz \
    sample3/filter/cleansweep.variants.vcf.gz \
    --output collection.fasta \
    --alpha 10 \
    --exclude \
    --exclude-log excluded_samples.txt
```

CleanSweep will write the sample IDs of excluded samples to `excluded_samples.txt`, one per line. `--exclude-log` requires `--exclude` to be set.