"""Tests for finding StrainGST reference FASTA files (cleansweep.io)."""
import pytest

from cleansweep.io import StrainGSTParser


@pytest.fixture
def database(tmp_path):
    """A database folder with one FASTA file per strain, in subfolders."""
    for path in ("db/a/Esch_coli_1.fa", "db/b/Kleb_pneu_2.fa", "db/b/Prot_mira_3.fa"):
        fasta = tmp_path / path
        fasta.parent.mkdir(parents=True, exist_ok=True)
        fasta.write_text(">contig\nACGT\n")
    return tmp_path / "db"


@pytest.fixture
def reports(tmp_path):
    """Two StrainGST strain reports (the first column is an index)."""
    first = tmp_path / "sample.chrom1.strains.tsv"
    first.write_text("i\tstrain\tgcontig\n0\tEsch_coli_1\t1\n1\tKleb_pneu_2\t1\n")
    second = tmp_path / "sample.chrom2.strains.tsv"
    second.write_text("i\tstrain\tgcontig\n0\tProt_mira_3\t1\n")
    return [first, second]


def test_finds_target_and_background(database, reports):
    fastas = StrainGSTParser().get_references("Esch_coli_1", reports, database)
    assert fastas["query"].endswith("a/Esch_coli_1.fa")
    assert sorted(f.split("/")[-1] for f in fastas["background"]) == [
        "Kleb_pneu_2.fa", "Prot_mira_3.fa"
    ]


def test_unknown_target_raises(database, reports):
    with pytest.raises(ValueError):
        StrainGSTParser().get_references("Unknown_strain", reports, database)


def test_missing_fasta_raises(database):
    with pytest.raises(RuntimeError, match="Could not find"):
        StrainGSTParser().find_fasta("Absent_strain", database)


def test_several_matching_fastas_raise(database):
    (database / "c").mkdir()
    (database / "c" / "Esch_coli_1.fa").write_text(">contig\nACGT\n")
    with pytest.raises(RuntimeError, match="multiple"):
        StrainGSTParser().find_fasta("Esch_coli_1", database)
