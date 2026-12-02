"""Tests for read alignment (cleansweep.align and `cleansweep align`)."""
import os
import shutil
import subprocess

import numpy as np
import pysam
import pytest

from cleansweep.align import BwaMem

pytestmark = pytest.mark.skipif(
    shutil.which("bwa") is None or shutil.which("samtools") is None,
    reason="bwa or samtools not available",
)

N_PAIRS = 200


def reverse_complement(sequence):
    return sequence[::-1].translate(str.maketrans("ACGT", "TGCA"))


@pytest.fixture(scope="module")
def reads_and_reference(tmp_path_factory):
    """A 5 kb reference and 200 error-free read pairs (100 bp, 300 bp inserts) from it."""
    rng = np.random.default_rng(5)
    reference = "".join(rng.choice(list("ACGT"), size=5_000))

    tmp = tmp_path_factory.mktemp("align")
    (tmp / "reference.fa").write_text(f">ref\n{reference}\n")

    with open(tmp / "reads_1.fq", "w") as r1, open(tmp / "reads_2.fq", "w") as r2:
        for i, start in enumerate(rng.integers(0, 5_000 - 300, size=N_PAIRS)):
            fragment = reference[start:start + 300]
            r1.write(f"@pair{i}/1\n{fragment[:100]}\n+\n{'I' * 100}\n")
            r2.write(f"@pair{i}/2\n{reverse_complement(fragment[-100:])}\n+\n{'I' * 100}\n")

    return tmp


class TestBwaMem:

    def test_writes_sorted_indexed_bam(self, reads_and_reference, tmp_path):
        data = reads_and_reference
        out = tmp_path / "aln.bam"
        BwaMem(threads=1, strictness=6).align(
            reads=[data / "reads_1.fq", data / "reads_2.fq"],
            reference=data / "reference.fa",
            output=out,
        )

        assert out.exists() and (tmp_path / "aln.bam.bai").exists()
        with pysam.AlignmentFile(str(out)) as bam:
            assert bam.header["HD"]["SO"] == "coordinate"
            mapped = sum(1 for read in bam if not read.is_secondary)
        assert mapped == 2 * N_PAIRS

    def test_missing_reads_raise(self, reads_and_reference, tmp_path):
        with pytest.raises(FileNotFoundError):
            BwaMem().align(
                reads=[tmp_path / "missing.fq"],
                reference=reads_and_reference / "reference.fa",
                output=tmp_path / "aln.bam",
            )

    @pytest.mark.parametrize("failing_step", ["index", "mem"])
    def test_failed_command_raises(self, failing_step, reads_and_reference, tmp_path, monkeypatch):
        # A fake bwa that fails at one step
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        fake_bwa = fake_bin / "bwa"
        fake_bwa.write_text(f'#!/bin/sh\n[ "$1" = "{failing_step}" ] && exit 1\nexit 0\n')
        fake_bwa.chmod(0o755)
        monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")

        with pytest.raises(RuntimeError):
            BwaMem().align(
                reads=[reads_and_reference / "reads_1.fq"],
                reference=reads_and_reference / "reference.fa",
                output=tmp_path / "aln.bam",
            )

    @pytest.mark.parametrize("threads,strictness", [(0, 6), (1, 0), (1.5, 6), (1, 2.5)])
    def test_invalid_settings_raise(self, threads, strictness):
        with pytest.raises(ValueError):
            BwaMem(threads=threads, strictness=strictness)


def test_cli_with_default_output_name(reads_and_reference, tmp_path):
    """`cleansweep align` writes alignment.bam to the working folder by default."""
    shutil.copy(reads_and_reference / "reference.fa", tmp_path / "reference.fa")
    rc = subprocess.run(
        [
            "cleansweep", "align",
            str(reads_and_reference / "reads_1.fq"), str(reads_and_reference / "reads_2.fq"),
            "--reference", str(tmp_path / "reference.fa"), "--threads", "2",
        ],
        capture_output=True,
        cwd=tmp_path,
    )
    assert rc.returncode == 0, rc.stderr.decode()
    assert (tmp_path / "alignment.bam").exists()
