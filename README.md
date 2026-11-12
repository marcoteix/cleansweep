# CleanSweep

[![Tests](https://img.shields.io/github/actions/workflow/status/marcoteix/cleansweep/tests.yml?branch=main&label=tests)](https://github.com/marcoteix/cleansweep/actions/workflows/tests.yml)
[![Coverage](https://img.shields.io/codecov/c/github/marcoteix/cleansweep?label=coverage)](https://codecov.io/gh/marcoteix/cleansweep)

Finds strain-specific single nucleotide variants from plate swipe data.

CleanSweep leverages allele coverage depths to call strain-specific single-nucleotide variants from short-read plate swipe data. It calls variants along the entire genome of target strains. Thus, CleanSweep allows genetic distances to be estimated using a common reference across samples.

CleanSweep uses the idea that alleles in a target strain should have similar depths of coverage. Firstly, it constructs a reference sequence representing target and background genomes. Secondly, plate sweep reads are aligned to this reference and variants are called. Lastly, CleanSweep filters the resulting single nucleotide variants, keeping those occurring in the target strain.

## Usage

### Input data

Before calling variants with CleanSweep, we need to detect strains in the plate swipe. We recommend using StrainGE, although any other strain-detection tool should also work. To run CleanSweep, we will need:

- FASTQ files with plate swipe reads for alignment.
- A set of reference sequences (FASTA), one for each strain detected in the plate swipe.

CleanSweep can only call variants for one strain at a time, so one of the detected strains should be our target strain.

### Preparing a reference for alignment

Prepare a reference for alignment and a ``.swp`` file we will be using later with ``cleansweep prepare``:
```
cleansweep prepare \
    target_strain.fa \
    --background other_strain_1.fa other_strain_2.fa other_strain_3.fa \
    --output output/directory/ \
    --min-identity 0.95 \
    --min-length 150
```

We recommend setting the ``--min-length`` option to the insert size.

We should now have two files in the output directory: one named ``cleansweep.prepare.swp`` and a FASTA file named ``cleansweep.reference.fa``.

### Aligning plate swipe reads

Next, we can align the plate swipe reads to the FASTA created by CleanSweep prepare with BWA. This alignment should be strict, so we use high mismatch, clip, open, and extend penalties. For convenience, we offer a ``cleansweep align`` command that wraps BWA MEM.

```
cleansweep align \
    reads1.fq \
    reads2.fq \
    --reference cleansweep.reference.fa \
    --output cleansweep.alignment.bam
```

### Calling variants with Pilon

We can now call variants with Pilon, setting the ``--fix bases``, ``--nostrays`` and ``-duplicates`` options.

```
pilon \
    --genome cleansweep.reference.fa \
    --frags cleansweep.alignment.bam \
    --output samplename \
    --outdir pilon \
    --changes \
    --vcf \
    --fix bases \
    --nostrays \
    --duplicates

bcftools view \
    pilon/samplename.vcf \
    -o pilon/samplename.vcf.gz \
    -O z

bcftools index pilon/samplename.vcf.gz
```

### Filtering SNVs with CleanSweep

Many of the variants called by Pilon are ambiguous, as there likely are multiple strains in your plate swipe. We will use the CleanSweep ``filter`` command to figure out which of the SNVs detected by Pilon are trully present in the target strain.

```
cleansweep filter \
    pilon/samplename.vcf.gz \
    cleansweep.prepare.swp \
    cleansweep \
    --min-depth 10 \
    --min-alt-bc 10 \
    --min-ref-bc 20 \
    --downsample 200 \
    --max-overdispersion 0.7 \
    --overdispersion-bias 1 \
    --n-coverage-sites 100000 \
    --seed 23 \
    --n-chains 5 \
    --n-draws 100000 \
    --n-burnin 1000 \
    --threads 5 \
    --verbosity 4
```

This command will create four files in ``./cleansweep``:
- **cleansweep.variants.vcf** contains the filtering results as a VCF file. 
- **cleansweep.filter.swp** is a binary file containing information about the filtering process.
- **cleansweep.posterior.swp** is a binary file containing the results from the MCMC sampling within the ``cleansweep filter`` command.
- **cleansweep.filter.log** is a log file.

SNVs trully present in the target strain will have a value of ``PASS`` in the ``FILTER`` field in ``cleansweep.variants.vcf``.

#### Multiallelic sites (microdiversity)

CleanSweep accounts for **multiallelic** sites, where several alleles co-exist in the target population (microdiversity). For each site it considers the read counts of all four alleles (A, C, G, T) and tests every combination of the observed alleles. A combination is only considered if every allele in it makes up at least a fraction ``--min-af`` (default 0.1) of the combination's combined read count, so alleles that contribute too small a share are treated as sequencing error within that combination. Because the target strain's total depth of coverage is modelled as a Negative Binomial, each combination is scored by the Negative Binomial likelihood of the *summed* read count of its alleles: the best combination is the set of alleles whose combined depth best matches the strain coverage.

Multiallelic sites are written as several lines in ``cleansweep.variants.vcf``, one alternate allele per line, each carrying the ``MULTI`` flag. The ``INFO`` field of each line includes:
- ``AD`` / ``RD``: the alternate and reference allele base counts.
- ``AF``: the estimated fraction of this alternate allele in the target population.
- ``LL``: the log-likelihood of the most likely combination of alleles.
- ``LLR``: the log-likelihood ratio between the most likely and the second most likely combination.
- ``PMULTI``: the probability that the site is multiallelic.


### Further filtering for a collection of samples

If you have run `cleansweep filter` on multiple plate swipes targeting the same strain, you can build a multiple sequence alignment (MSA) in FASTA format with `cleansweep collection`. This step converts each per-sample VCF to a nucleotide sequence, detects samples that are unexpectedly dissimilar from all others — likely indicating insufficient filtering by `cleansweep filter` — and either removes their sample-private SNPs or excludes them from the MSA entirely.

```
cleansweep collection \
    sample1/cleansweep.variants.vcf.gz \
    sample2/cleansweep.variants.vcf.gz \
    sample3/cleansweep.variants.vcf.gz \
    --output collection.fasta \
    --alpha 10 \
    --min-coverage 10
```

**How the outlier filter works:**

1. Each per-sample VCF is converted to a nucleotide sequence. Positions with coverage below `--min-coverage` are encoded as `N`.
2. For each sample, CleanSweep computes the maximum ANI to any other sample in the dataset, producing one value per sample.
3. The median and interquartile range (IQR) of these per-sample maximum ANIs are computed.
4. Any sample whose maximum ANI falls below `median - alpha × IQR` is flagged as a divergent outlier.
5. By default, flagged samples are cleaned in place: their sample-private SNPs (positions differing from all other samples) are replaced with the per-site consensus base of the remaining samples.

`--alpha` controls how aggressively outliers are detected. Larger values (default: 10) are more permissive and only flag extreme outliers; smaller values flag more samples.

**Excluding outlier samples instead of cleaning them**

Use `--exclude` to remove flagged samples from the MSA entirely rather than cleaning them:

```
cleansweep collection \
    sample1/cleansweep.variants.vcf.gz \
    sample2/cleansweep.variants.vcf.gz \
    sample3/cleansweep.variants.vcf.gz \
    --output collection.fasta \
    --alpha 10 \
    --exclude
```

When `--exclude` is set, flagged samples are dropped from the output FASTA. Samples that are not flagged are unaffected.

To record which samples were excluded, pass a file path to `--exclude-log`:

```
cleansweep collection \
    sample1/cleansweep.variants.vcf.gz \
    sample2/cleansweep.variants.vcf.gz \
    sample3/cleansweep.variants.vcf.gz \
    --output collection.fasta \
    --alpha 10 \
    --exclude \
    --exclude-log excluded_samples.txt
```

CleanSweep will write the sample IDs of excluded samples to `excluded_samples.txt`, one per line. `--exclude-log` requires `--exclude` to be set.