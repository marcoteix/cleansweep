"""Tests of the CleanSweep 2 VCF writer and reader (cleansweep.vcf)."""

import subprocess

import numpy as np
import pysam
import pytest

from cleansweep.vcf import (
    FILTER_DEFINITIONS, INFO_DEFINITIONS, OutputLine, SiteOutput, WriterSettings, base_counts,
    default_alt, is_cleansweep2_vcf, read_variants, write_variants_vcf,
)
from conftest import HAS_BCFTOOLS

pytestmark = pytest.mark.skipif(not HAS_BCFTOOLS, reason="bcftools not available")


def test_default_alt_and_base_counts():
    assert default_alt("A", ("C", "G"), (10, 3, 3)) == "C"          # tie: A, C, G, T order
    assert default_alt("A", (), (10,)) is None
    assert base_counts("A", ("G", "T"), (10, 3, 1)) == (10, 0, 3, 1)


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """A small mpileup VCF on two contigs, and the output VCF written from it."""
    directory = tmp_path_factory.mktemp("vcf")
    header = pysam.VariantHeader()
    for contig, length in [("c1", 10), ("c2", 5)]:
        header.add_line(f"##contig=<ID={contig},length={length}>")
    header.add_line('##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allele depths">')
    header.add_line('##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">')
    header.add_sample("bam")
    mpileup = directory / "mpileup.vcf.gz"
    records = [("c1", 1, "A", ("<*>",), (50, 0)), ("c1", 2, "C", ("T", "<*>"), (45, 2, 0)),
               ("c1", 3, "G", ("A", "T", "<*>"), (30, 25, 20, 0)),
               ("c1", 4, "T", ("C", "<*>"), (5, 40, 0)), ("c1", 5, "A", ("<*>",), (6, 0)),
               ("c2", 1, "C", ("G", "<*>"), (40, 30, 0))]
    with pysam.VariantFile(str(mpileup), "wz", header=header) as out:
        for contig, pos, ref, alts, depths in records:
            record = out.new_record(contig=contig, start=pos - 1, stop=pos,
                                    alleles=(ref, *alts))
            record.samples["bam"]["AD"] = depths
            record.samples["bam"]["DP"] = sum(depths)
            out.write(record)
    pysam.tabix_index(str(mpileup), preset="vcf", force=True, csi=True)

    sites = {
        "c1": {
            3: SiteOutput(3, "LINKAGE", [
                OutputLine("A", "PASS", "1", {"TAD": 20, "AF": 0.5, "AFLO": 0.3, "AFHI": 0.7}),
                OutputLine("T", "FAIL", "0", {"TAD": 0, "AF": 0.0}),
            ], {"METHOD": "LINKAGE", "TA": ("A", "G"), "MULTI": True, "TRD": 20, "RAF": 0.5,
                "MLOD": 1.25, "NMARK": 4, "NSTRAIN": 1, "NREADS": 70}),
            4: SiteOutput(4, "DEPTH", [OutputLine("C", "LowRefBC", "1", {"AF": 1.0, "PT": 0.99,
                                                                         "FAD": 38})],
                          {"METHOD": "DEPTH", "TA": ("C",), "MMQ": 60.0, "FDP": 43,
                           "FRD": 5, "NMARK": 0, "NSTRAIN": 0}),
        },
        "c2": {1: SiteOutput(1, "MARKER", [OutputLine("G", "RefVar", "0")],
                             {"METHOD": "MARKER", "TA": ("C",), "NMARK": 1, "NSTRAIN": 1})},
    }
    settings = WriterSettings(sample_name="sampleX", contigs={"c1": 10, "c2": 5},
                              reference=None, command="pytest", extra={"BAM": "x.bam"},
                              min_depth=10)
    output = directory / "out.vcf.gz"
    counts = write_variants_vcf(mpileup, output, sites,
                                {"c1": np.array([], dtype=np.int64), "c2": np.array([1])},
                                settings, directory / "tmp", threads=2)
    return output, counts


def test_lines(written):
    output, counts = written
    variants = read_variants(output)
    # Every covered position, one line per alt at candidate sites
    assert list(zip(variants.chrom, variants.pos, variants.alt)) == [
        ("c1", 1, "."), ("c1", 2, "T"), ("c1", 3, "A"), ("c1", 3, "T"), ("c1", 4, "C"),
        ("c1", 5, "."), ("c2", 1, "G")]
    assert variants["filter"].tolist() == ["LowAltBC", "LowAltBC", "PASS", "FAIL", "LowRefBC",
                                           "LowCov", "RefVar"]
    assert variants["gt"].tolist() == ["0", "0", "1", "0", "1", ".", "0"]
    assert counts[("lines", "LowAltBC")] == 2 and counts[("calls", "PASS")] == 1


def test_values_round_trip(written):
    variants = read_variants(written[0]).set_index(["chrom", "pos", "alt"])
    line = variants.loc[("c1", 3, "A")]
    assert (line.DP, line.RD, line.AD, line.BC) == (75, 30, 25, "25,0,30,20")
    assert (line.TAD, line.TRD, line.AF, line.RAF, line.MLOD) == (20, 20, 0.5, 0.5, 1.25)
    assert line.MULTI and line.TA == "A,G" and line.METHOD == "LINKAGE"
    assert variants.loc[("c1", 3, "T")].AD == 20
    assert variants.loc[("c1", 1, ".")].TA == "A"                  # LowAltBC: the reference
    assert variants.loc[("c1", 5, ".")].DP == 6                      # LowCov line
    assert variants.loc[("c2", 1, "G")].MARKERSITE
    assert not variants.loc[("c1", 3, "A")].MARKERSITE


def test_header(written):
    header = subprocess.run(["bcftools", "view", "-h", str(written[0])], capture_output=True,
                            text=True, check=True).stdout
    for name in INFO_DEFINITIONS:
        assert f"##INFO=<ID={name}," in header
    for name in FILTER_DEFINITIONS:
        assert f"##FILTER=<ID={name}," in header
    assert "##contig=<ID=c1,length=10>" in header and "##contig=<ID=c2,length=5>" in header
    assert "##source=CleanSweep v" in header and "##CleanSweepCommand=" in header
    assert "##FORMAT=<ID=GT," in header and header.rstrip().endswith("sampleX")
    assert is_cleansweep2_vcf(written[0])


def test_bcftools_and_pysam_read_it(written):
    output = written[0]
    called = subprocess.run(["bcftools", "view", "-H", "-i", 'GT="1"', str(output)],
                            capture_output=True, text=True, check=True).stdout.splitlines()
    passing = subprocess.run(["bcftools", "view", "-H", "-f", "PASS,LowRefBC", str(output)],
                             capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(called) == 2 and called == passing
    with pysam.VariantFile(str(output)) as vcf:
        records = list(vcf.fetch("c1", 2, 3))
    assert [record.alts for record in records] == [("A",), ("T",)]
    assert records[0].info["TA"] == ("A", "G")
