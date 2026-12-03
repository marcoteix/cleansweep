"""Tests for command-line argument handling (cleansweep.main and cleansweep.cli)."""
import argparse
import subprocess

import pytest

from cleansweep.__version__ import __version__
from cleansweep.cli.filter import FilterCmd, overdispersion_limit

SUBCOMMANDS = ["prepare", "align", "filter", "inspect", "collection"]


def run(*args, **kwargs):
    return subprocess.run(["cleansweep", *args], capture_output=True, text=True, **kwargs)


def test_version():
    rc = run("--version")
    assert rc.returncode == 0
    assert __version__ in rc.stdout


def test_no_subcommand_shows_usage_error():
    rc = run()
    assert rc.returncode == 2
    assert "required: command" in rc.stderr


@pytest.mark.parametrize("subcommand", SUBCOMMANDS)
def test_subcommand_help(subcommand):
    rc = run(subcommand, "--help")
    assert rc.returncode == 0
    assert "usage" in rc.stdout


def test_collection_requires_output():
    rc = run("collection", "sample.vcf")
    assert rc.returncode == 2
    assert "--output" in rc.stderr


def test_filter_rejects_overdispersion_below_half():
    rc = run("filter", "in.vcf.gz", "prepare.swp", "out", "--max-overdispersion", "0.2")
    assert rc.returncode == 2
    assert "between 0.5 and 1" in rc.stderr


def test_filter_defaults():
    parser = argparse.ArgumentParser()
    FilterCmd().add_arguments(parser)
    args = parser.parse_args(["in.vcf.gz", "prepare.swp", "out"])
    assert args.method == "mixture"
    assert args.max_overdispersion == 0.7


@pytest.mark.parametrize("value", ["0.5", "0.7", "1"])
def test_overdispersion_limit_accepts(value):
    assert overdispersion_limit(value) == float(value)


@pytest.mark.parametrize("value", ["0.49", "1.2", "abc"])
def test_overdispersion_limit_rejects(value):
    with pytest.raises(argparse.ArgumentTypeError):
        overdispersion_limit(value)


@pytest.mark.parametrize("how", ["stats", "query-depths", "all"])
def test_inspect_requires_filter_file(how, tmp_path):
    rc = run("inspect", "in.vcf", str(tmp_path / "out"), "--how", how)
    assert rc.returncode != 0
    assert "--cleansweep" in rc.stderr


def test_prepare_file_requires_database(tmp_path):
    rc = run("prepare", "strain", "--file", "report.tsv", "-o", str(tmp_path / "out"))
    assert rc.returncode != 0
    assert "--database" in rc.stderr
