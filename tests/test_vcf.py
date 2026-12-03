"""Tests for reading and writing VCF files (cleansweep.vcf)."""
import subprocess
import warnings

import pandas as pd
import pysam
import pytest

from cleansweep.vcf import (
    VCF,
    format_vcf_header,
    get_info_value,
    write_full_vcf,
    write_vcf,
)
from conftest import (
    PILON_AMB_LOWCOV,
    PILON_CHROM,
    PILON_INDEL,
    PILON_LEN,
    PILON_TRUE_VARIANTS,
)


def bcftools_warnings(vcf):
    """Return what bcftools prints on stderr while reading a VCF file."""
    rc = subprocess.run(
        ["bcftools", "view", "-o", "/dev/null", str(vcf)], capture_output=True, text=True
    )
    assert rc.returncode == 0, rc.stderr
    return rc.stderr


def records(vcf):
    """Data lines of a plain-text VCF, split into fields."""
    return [
        line.split("\t") for line in vcf.read_text().splitlines() if not line.startswith("#")
    ]


class TestGetInfoValue:

    def test_reads_integer(self):
        assert get_info_value("DP=30;MQ=60", "MQ", dtype=int) == 60

    def test_reads_string(self):
        assert get_info_value("DP=30;BC=1,2,3,4", "BC", dtype=str) == "1,2,3,4"

    def test_missing_tag_is_none(self):
        assert get_info_value("DP=30", "MQ") is None

    def test_unconvertible_value_is_none(self):
        assert get_info_value("CSP=.", "CSP", dtype=int) is None


class TestRead:

    def test_reads_all_single_base_records(self, pilon_vcf):
        vcf = VCF(pilon_vcf).read(chrom=None)
        # Every position except the indel
        assert len(vcf) == PILON_LEN - 1
        assert PILON_INDEL not in vcf.pos.values

    def test_keeps_indels_when_asked(self, pilon_vcf):
        vcf = VCF(pilon_vcf).read(chrom=None, filter_indels=False, add_base_counts=False)
        assert len(vcf) == PILON_LEN

    def test_adds_allele_depths(self, pilon_vcf):
        vcf = VCF(pilon_vcf).read(chrom=PILON_CHROM).set_index("pos")
        site = vcf.loc[PILON_TRUE_VARIANTS[0]]
        assert site.alt_bc > 30 and site.ref_bc == 1
        assert {"depth", "mapq", "p_alt", "base_counts"} <= set(vcf.columns)

    def test_missing_alt_taken_from_base_counts(self, pilon_vcf):
        vcf = VCF(pilon_vcf).read(chrom=None).set_index("pos")
        # Amb sites have ALT "." in the file and a minority base with 15 reads
        assert (vcf.alt != ".").all()
        assert vcf.loc[455, "alt_bc"] == 15

    def test_other_contig_gives_empty_table(self, pilon_vcf):
        assert VCF(pilon_vcf).read(chrom="not_a_contig").empty

    def test_include_expression_as_string(self, pilon_vcf):
        vcf = VCF(pilon_vcf).read(chrom=None, include="INFO/AC>0")
        assert set(vcf.pos) == set(PILON_TRUE_VARIANTS) | set(PILON_AMB_LOWCOV) | {2705}

    def test_exclude_expression_as_string(self, pilon_vcf):
        vcf = VCF(pilon_vcf).read(chrom=None, exclude='FILTER="LowCov"', add_base_counts=False)
        assert not vcf["filter"].eq("LowCov").any()

    def test_expression_list_is_rejected(self, pilon_vcf):
        with pytest.raises(TypeError):
            VCF(pilon_vcf).read(chrom=None, include=["INFO/AC>0"])

    def test_several_filter_values(self, pilon_vcf):
        vcf = VCF(pilon_vcf).read(chrom=None, filters=["LowCov", "Amb"], add_base_counts=False)
        assert set(vcf["filter"]) == {"LowCov", "Amb", "Amb;LowCov"}

    def test_single_filter_value_as_string(self, pilon_vcf):
        vcf = VCF(pilon_vcf).read(chrom=None, filters="LowCov", add_base_counts=False)
        # Records with LowCov among their FILTER flags
        assert set(vcf["filter"]) == {"LowCov", "Amb;LowCov"}

    def test_empty_result_has_columns_and_no_warnings(self, pilon_vcf):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            vcf = VCF(pilon_vcf).read(chrom=None, include="POS<0")
        assert vcf.empty
        assert {"chrom", "pos", "alt_bc", "ref_bc"} <= set(vcf.columns)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(RuntimeError):
            VCF(tmp_path / "missing.vcf").read(chrom=None)

    def test_header_ends_with_chrom_line(self, pilon_vcf):
        header = VCF(pilon_vcf).get_header()
        assert header.splitlines()[-1].startswith("#CHROM")


class TestFormatHeader:

    def test_adds_cleansweep_descriptions_before_chrom_line(self, pilon_vcf):
        header = format_vcf_header(VCF(pilon_vcf).get_header(), chrom=PILON_CHROM, ref="ref.fa")
        lines = header.splitlines()
        assert lines[-1].startswith("#CHROM")
        for text in ("ID=PILON", "ID=CSP", "ID=RefVar", "##CleanSweepChrom", "##CleanSweepReference"):
            assert any(text in line for line in lines[:-1])

    def test_does_not_declare_an_id_twice(self, pilon_vcf):
        header = format_vcf_header(VCF(pilon_vcf).get_header())
        # Pilon already declares INFO/BC and FILTER/LowCov
        assert header.count("##INFO=<ID=BC,") == 1
        assert header.count("##FILTER=<ID=LowCov,") == 1

    def test_without_filters(self, pilon_vcf):
        header = format_vcf_header(VCF(pilon_vcf).get_header(), add_filters=False)
        assert "ID=CSP" not in header

    def test_header_types_follow_the_vcf_specification(self, pilon_vcf):
        header = format_vcf_header(VCF(pilon_vcf).get_header())
        # Pilon declares MQ and BQ as Integer
        assert "##INFO=<ID=MQ,Number=1,Type=Float," in header
        assert "##INFO=<ID=BQ,Number=1,Type=Float," in header
        # AD has one value per allele
        assert "##INFO=<ID=AD,Number=R,Type=Integer," in header


class TestWriteVcf:

    def test_written_file_reads_without_warnings(self, pilon_vcf, tmp_path):
        vcf = VCF(pilon_vcf).read(chrom=None)
        out = tmp_path / "out.vcf"
        write_vcf(vcf, out, VCF(pilon_vcf).get_header(), chrom=PILON_CHROM)

        assert bcftools_warnings(out) == ""
        assert sum(1 for _ in pysam.VariantFile(str(out))) == len(vcf)
        assert out.read_text().endswith("\n")

    def test_multiple_pilon_filters_are_comma_separated(self, pilon_vcf, tmp_path):
        vcf = VCF(pilon_vcf).read(chrom=None)
        out = tmp_path / "out.vcf"
        write_vcf(vcf, out, VCF(pilon_vcf).get_header())

        site = [r for r in records(out) if int(r[1]) == PILON_AMB_LOWCOV[0]][0]
        assert "PILON=Amb,LowCov" in site[7].split(";")

    def test_cleansweep_results_set_filter_and_genotype(self, pilon_vcf, tmp_path):
        vcf = VCF(pilon_vcf).read(chrom=None).iloc[:3]
        vcf = vcf.assign(cleansweep_filter=["PASS", "FAIL", pd.NA], p_alt=[2.71828, -0.4, pd.NA])
        out = tmp_path / "out.vcf"
        write_vcf(vcf, out, VCF(pilon_vcf).get_header())

        rows = records(out)
        assert [r[6] for r in rows] == ["PASS", "FAIL", vcf["filter"].iloc[2]]
        assert [r[9] for r in rows] == ["1", "0", "0"]
        # The score is rounded, not truncated to an integer
        assert [[f for f in r[7].split(";") if f.startswith("CSP=")] for r in rows] == [
            ["CSP=2.718"], ["CSP=-0.4"], ["CSP=."],
        ]
        assert bcftools_warnings(out) == ""

    def test_allele_depths(self, pilon_vcf, tmp_path):
        """AD has the REF and ALT base counts, or "." if they are unknown."""
        vcf = VCF(pilon_vcf).read(chrom=None).iloc[:3]
        vcf = vcf.assign(alt=["T", "A,T", "G"], ref_bc=[12, 5, pd.NA], alt_bc=[30, 7, pd.NA])
        out = tmp_path / "out.vcf"
        write_vcf(vcf, out, VCF(pilon_vcf).get_header())

        assert [[f for f in r[7].split(";") if f.startswith("AD=")] for r in records(out)] == [
            ["AD=12,30"], ["AD=."], ["AD=."],
        ]
        assert bcftools_warnings(out) == ""

    def test_score_is_read_back(self, pilon_vcf, tmp_path):
        vcf = VCF(pilon_vcf).read(chrom=None).iloc[:2]
        vcf = vcf.assign(cleansweep_filter=["PASS", "FAIL"], p_alt=[2.718, -0.4])
        out = tmp_path / "out.vcf"
        write_vcf(vcf, out, VCF(pilon_vcf).get_header())

        assert VCF(out).read(chrom=None)["p_alt"].tolist() == [2.718, -0.4]

    def test_empty_table(self, pilon_vcf, tmp_path):
        vcf = VCF(pilon_vcf).read(chrom=None, include="POS<0")
        out = tmp_path / "out.vcf"
        write_vcf(vcf, out, VCF(pilon_vcf).get_header())
        assert records(out) == []
        assert bcftools_warnings(out) == ""


class TestWriteFullVcf:

    @pytest.fixture
    def full_output(self, pilon_vcf, tmp_path):
        """write_full_vcf with two evaluated sites: one PASS and one FAIL."""
        evaluated = VCF(pilon_vcf).read(chrom=None).set_index("pos", drop=False)
        evaluated = evaluated.loc[[PILON_TRUE_VARIANTS[0], PILON_TRUE_VARIANTS[1]]]
        evaluated = evaluated.assign(cleansweep_filter=["PASS", "FAIL"], p_alt=[5, -1])

        out = tmp_path / "full.vcf"
        write_full_vcf(
            evaluated.reset_index(drop=True), pilon_vcf, out,
            VCF(pilon_vcf).get_header(), chrom=[PILON_CHROM], min_dp=5,
        )
        return {int(r[1]): r for r in records(out)}

    def test_every_single_base_site_is_written(self, full_output):
        assert len(full_output) == PILON_LEN - 1

    def test_evaluated_sites_keep_their_result(self, full_output):
        assert full_output[PILON_TRUE_VARIANTS[0]][6] == "PASS"
        assert full_output[PILON_TRUE_VARIANTS[0]][9] == "1"
        assert full_output[PILON_TRUE_VARIANTS[1]][6] == "FAIL"

    def test_low_depth_sites_are_lowcov(self, full_output):
        assert full_output[1][6] == "LowCov"

    def test_other_sites_fail_with_reference_genotype(self, full_output):
        # A reference call, an unevaluated Amb site and an unevaluated PASS variant
        for pos in (100, 455, PILON_TRUE_VARIANTS[2]):
            assert full_output[pos][6] == "FAIL"
            assert full_output[pos][9] == "0"

    def test_pilon_tag_keeps_original_filter(self, full_output):
        assert "PILON=Amb" in full_output[455][7].split(";")
        assert "PILON=PASS" in full_output[100][7].split(";")
