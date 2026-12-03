# CleanSweep

[![Tests](https://img.shields.io/github/actions/workflow/status/marcoteix/cleansweep/tests.yml?branch=main&label=tests)](https://github.com/marcoteix/cleansweep/actions/workflows/tests.yml)
[![Coverage](https://img.shields.io/codecov/c/github/marcoteix/cleansweep?label=coverage)](https://codecov.io/gh/marcoteix/cleansweep)
[![Docs](https://img.shields.io/github/actions/workflow/status/marcoteix/cleansweep/docs.yml?branch=main&label=docs)](https://marcoteix.github.io/cleansweep)

CleanSweep finds the single nucleotide variants of one bacterial strain using sequencing data from a **plate sweep**: a sample that contains several strains, such as all the colonies scraped from a culture plate.

When reads from several strains are aligned to one reference, a variant caller reports the variants of all the strains together. CleanSweep keeps the variants of the strain you are interested in (the *target strain*) and removes those of the other strains. It relies on a simple idea: all the alleles of the target strain should be covered by a similar number of reads.

CleanSweep reports every position of the target genome, so results from many samples share the same reference and can be compared directly. It can also combine them into a multiple sequence alignment.

**Documentation: <https://marcoteix.github.io/cleansweep>**

## Installation

With [Bioconda](https://bioconda.github.io) (includes all the required programs, plus Pilon):

```bash
conda create -n cleansweep -c conda-forge -c bioconda cleansweep pilon
conda activate cleansweep
```

From source, with the required programs (bcftools, MUMmer, BWA, samtools) installed by conda:

```bash
git clone https://github.com/marcoteix/cleansweep.git
cd cleansweep
conda create -n cleansweep -c conda-forge -c bioconda python=3.12 bcftools mummer4 bwa samtools pilon
conda activate cleansweep
pip install .
```

With Docker (Pilon not included):

```bash
docker pull marcoteix/cleansweep:v1.0.0
```

See the [installation guide](https://marcoteix.github.io/cleansweep/installation.html) for details.

## Quick start

You need the reads of the plate sweep, the genome of the target strain, and the genomes of the other strains in the sample (for example, from [StrainGE](https://strainge.readthedocs.io)).

```bash
# 1. Build a reference with the target and background genomes
cleansweep prepare target.fa --background other1.fa other2.fa --output prepare

# 2. Align the reads
cleansweep align reads_1.fq.gz reads_2.fq.gz --reference prepare/cleansweep.reference.fa --output alignment.bam

# 3. Call variants with Pilon, then compress and index the VCF
pilon --genome prepare/cleansweep.reference.fa --frags alignment.bam --output sample --outdir pilon \
    --changes --vcf --fix bases --nostrays --duplicates
bcftools view pilon/sample.vcf -O z -o pilon/sample.vcf.gz
bcftools index pilon/sample.vcf.gz

# 4. Keep the variants of the target strain
cleansweep filter pilon/sample.vcf.gz prepare/cleansweep.prepare.swp filter

# 5. Summarize the results
cleansweep inspect filter/cleansweep.variants.vcf inspect --cleansweep filter/cleansweep.filter.swp --how all
```

Variants of the target strain have `PASS` in the `FILTER` column of `filter/cleansweep.variants.vcf`. To combine many samples into an alignment, see `cleansweep collection` in the [user guide](https://marcoteix.github.io/cleansweep/user_guide.html).

## License

MIT. See [LICENSE](LICENSE).
