"""Tests of cleansweep.mpileup."""

import json

import pysam
import pytest

from cleansweep.mpileup import (
    iter_sites, mpileup_command, read_mpileup_alleles, run_mpileup, split_regions,
)
from conftest import HAS_BCFTOOLS

pytestmark = pytest.mark.skipif(not HAS_BCFTOOLS, reason="bcftools not available")


def test_command_options():
    command = mpileup_command("x.bam", "ref.fa", "c:1-100", "out.bcf", min_base_quality=13)
    joined = " ".join(command)
    for option in ["--fasta-ref ref.fa", "--regions c:1-100", "--skip-indels", "--min-BQ 13",
                   "--min-MQ 0", "--no-BAQ", "--count-orphans",
                   "--skip-any-set UNMAP,SECONDARY,QCFAIL,DUP,SUPPLEMENTARY",
                   "--max-depth 1000000", "--annotate FORMAT/AD,FORMAT/DP", "--output-type b"]:
        assert option in joined
    assert "--ignore-overlaps" not in joined          # overlapping mates counted once


def test_split_regions():
    assert split_regions({"a": 10, "b": 3}, 2) == [("a", 1, 5), ("a", 6, 10), ("b", 1, 1),
                                                   ("b", 2, 3)]
    assert split_regions({"a": 10}, 1) == [("a", 1, 10)]


@pytest.fixture
def mpileup_like_vcf(tmp_path):
    """A small VCF in the format of bcftools mpileup (FORMAT/AD and DP)."""
    header = pysam.VariantHeader()
    header.add_line("##contig=<ID=c,length=100>")
    header.add_line('##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allele depths">')
    header.add_line('##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">')
    header.add_sample("s")
    path = tmp_path / "m.vcf.gz"
    rows = [(1, "A", ("<*>",), (30, 0)), (2, "C", ("T", "<*>"), (20, 12, 0)),
            (3, "G", ("A", "T", "<*>"), (5, 15, 11, 0)), (4, "T", ("C", "<*>"), (40, 9, 0))]
    with pysam.VariantFile(str(path), "wz", header=header) as out:
        for pos, ref, alts, depths in rows:
            record = out.new_record(contig="c", start=pos - 1, stop=pos, alleles=(ref, *alts))
            record.samples["s"]["AD"] = depths
            record.samples["s"]["DP"] = sum(depths)
            out.write(record)
    pysam.tabix_index(str(path), preset="vcf", force=True, csi=True)
    return path


def test_read_alleles(mpileup_like_vcf):
    alleles = read_mpileup_alleles(mpileup_like_vcf, min_alt_depth=10)
    assert alleles[["position", "ref_allele", "alt_allele", "ref_depth", "alt_depth",
                    "depth"]].values.tolist() == [[2, "C", "T", 20, 12, 32],
                                                  [3, "G", "A", 5, 15, 31],
                                                  [3, "G", "T", 5, 11, 31]]


def test_iter_sites(mpileup_like_vcf):
    sites = list(iter_sites(mpileup_like_vcf, "c", 1, 3))
    assert sites[0] == (1, "A", (), (30,), 30)
    assert sites[2] == (3, "G", ("A", "T"), (5, 15, 11), 31)


def test_run_and_reuse(sim_sample, tmp_path):
    output = tmp_path / "m.vcf.gz"
    run_mpileup(sim_sample.bam, sim_sample.reference, sim_sample.contigs, output, threads=2)
    assert output.exists() and output.with_name("m.vcf.gz.csi").exists()
    commands = json.loads(output.with_name("m.vcf.gz.json").read_text())
    assert len(commands["mpileup"]) == 4            # 2 contigs x 2 regions
    # Only the target's contigs are piled up
    assert {record.chrom for record in pysam.VariantFile(str(output))} == {"T1", "T2"}

    modified = output.stat().st_mtime_ns
    run_mpileup(sim_sample.bam, sim_sample.reference, sim_sample.contigs, output, threads=2,
                reuse=True)
    assert output.stat().st_mtime_ns == modified    # reused, not re-run
