"""Tests of the command line: every subcommand's help, and end-to-end filter and call runs."""

import subprocess

import pytest

from cleansweep.align import BwaMem
from cleansweep.vcf import read_variants
from conftest import HAS_ALIGN_TOOLS, HAS_BCFTOOLS


@pytest.mark.parametrize("command", ["prepare", "align", "filter", "call", "inspect",
                                     "collection"])
def test_help(command):
    result = subprocess.run(["cleansweep", command, "--help"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout


def test_version():
    from cleansweep import __version__
    result = subprocess.run(["cleansweep", "--version"], capture_output=True, text=True)
    assert __version__ in result.stdout


@pytest.mark.skipif(not HAS_BCFTOOLS, reason="bcftools not available")
def test_filter_end_to_end(sim_sample, tmp_path):
    result = subprocess.run(
        ["cleansweep", "filter", str(sim_sample.bam), str(sim_sample.prepare),
         str(tmp_path / "out"), "-t", "2", "-V", "2", "--sample-name", "s1",
         "--min-ref-bc", "20", "--no-depth-check"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    out = tmp_path / "out"
    for name in ["cleansweep.variants.vcf.gz", "cleansweep.variants.vcf.gz.tbi",
                 "cleansweep.filter.csp", "cleansweep.filter.log"]:
        assert (out / name).exists(), name
    assert "Done." in (out / "cleansweep.filter.log").read_text()
    header = subprocess.run(["bcftools", "view", "-h", str(out / "cleansweep.variants.vcf.gz")],
                            capture_output=True, text=True).stdout
    assert header.rstrip().endswith("s1")
    # --no-depth-check: MLOD is never written
    variants = read_variants(out / "cleansweep.variants.vcf.gz", include='INFO/METHOD!="."')
    assert variants.MLOD.isna().all()


@pytest.mark.skipif(not HAS_ALIGN_TOOLS, reason="bwa, samtools, bcftools or nucmer missing")
def test_call_end_to_end(call_inputs, tmp_path):
    out = tmp_path / "sample42"
    result = subprocess.run(
        ["cleansweep", "call", str(call_inputs.target), "--background",
         str(call_inputs.background), "--reads", *map(str, call_inputs.reads), "--output",
         str(out), "-t", "2", "-mi", "0.95", "-ml", "150", "-Nc", "5000"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    for path in ["prepare/cleansweep.reference.fa", "prepare/cleansweep.prepare.swp",
                 "align/cleansweep.alignment.bam", "align/cleansweep.alignment.bam.bai",
                 "filter/cleansweep.variants.vcf.gz", "filter/cleansweep.filter.csp"]:
        assert (out / path).exists(), path

    variants = read_variants(out / "filter" / "cleansweep.variants.vcf.gz")
    # The sample name defaults to the output folder's name
    header = subprocess.run(["bcftools", "view", "-h", str(out / "filter" /
                                                          "cleansweep.variants.vcf.gz")],
                            capture_output=True, text=True).stdout
    assert header.rstrip().endswith("sample42")
    # The target's fixed variants in the shared region are called, the background's are not
    is_called = variants["gt"] == "1"
    called = set(zip(variants.loc[is_called, "chrom"], variants.loc[is_called, "pos"],
                     variants.loc[is_called, "alt"]))
    for name in ["linkage_variant", "linkage_neighbour", "depth_variant", "gap_variant",
                 "contig2_variant"]:
        contig, position, _, alt = call_inputs.truth[name]
        assert (contig, position, alt) in called, name
    for name in ["linkage_background", "depth_background"]:
        contig, position, _, alt = call_inputs.truth[name]
        assert (contig, position, alt) not in called, name


@pytest.mark.skipif(not HAS_ALIGN_TOOLS, reason="bwa or samtools missing")
def test_align_reports_bwa_failure(call_inputs, tmp_path):
    """bwa mem's failure must not go unnoticed (it once checked the return code too early)."""
    import shutil
    reference = tmp_path / "ref.fa"
    shutil.copy(call_inputs.target, reference)
    unreadable = tmp_path / "not_a_fastq"
    unreadable.mkdir()                      # bwa mem cannot open a directory as reads
    with pytest.raises(RuntimeError, match="bwa"):
        BwaMem(threads=1).align([unreadable], reference, tmp_path / "out.bam")
