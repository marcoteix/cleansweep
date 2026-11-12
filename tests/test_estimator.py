"""Tests of cleansweep.estimator: per-site estimates, no calls, and the per-site tasks."""

import numpy as np
import pandas as pd
import pytest

from cleansweep.depth_model import DepthModel
from cleansweep.estimator import (
    AlleleFractionEstimator, CandidateAllele, EstimatorSettings, Site,
)
from cleansweep.markers import MarkerIndex
from cleansweep.reads import ReadFilters
from synthetic import Alignment, random_sequence, write_bam


@pytest.fixture(scope="module")
def low_mq_bam(tmp_path_factory):
    """A contig where every alignment covering position 100 has MAPQ 0 (e.g., a repeat)."""
    directory = tmp_path_factory.mktemp("low_mq")
    rng = np.random.default_rng(1)
    reference = {"c": random_sequence(rng, 400)}
    alignments = [Alignment(f"r{i}", "c", start, [("M", 50)],
                            reference["c"][start:start + 50], [30] * 50, 0, mapping_quality=0)
                  for i, start in enumerate(range(60, 100, 2))]
    alignments += [Alignment(f"s{i}", "c", 250 + i, [("M", 50)],
                             reference["c"][250 + i:300 + i], [30] * 50, 0, mapping_quality=60)
                   for i in range(20)]
    return write_bam(directory / "low_mq.bam", reference, alignments), reference


def _estimator(bam, markers=None, **settings):
    markers = markers if markers is not None else pd.DataFrame(
        columns=["contig", "position", "ref", "alt", "background_strain"])
    return AlleleFractionEstimator(
        bam, MarkerIndex(markers, window=1000), EstimatorSettings(**settings),
        coverage_r=100.0, coverage_p=0.5,
        depth_model=DepthModel(100.0, 0.5, background_kde=None), target_prior=0.5)


def test_depth_site_low_mapping_quality(low_mq_bam):
    bam, reference = low_mq_bam
    site = Site("c", 100, reference["c"][99], [CandidateAllele("A", 20, 20, -5.0, -5.0)],
                has_markers=False)
    estimate = _estimator(bam).estimate(site)
    assert estimate.method == "DEPTH" and estimate.status == "LowMQ"
    assert estimate.mean_mapping_quality == 0 and estimate.predicted is None
    # 0 turns the check off: the candidate is then decided from its depths
    estimate = _estimator(bam, min_mean_mapping_quality=0).estimate(site)
    assert estimate.status == "ok" and estimate.predicted is not None


def test_linkage_site_without_reads_left(low_mq_bam):
    # Every read at position 100 has MAPQ 0, so the read filters leave none
    bam, reference = low_mq_bam
    markers = pd.DataFrame({"contig": ["c"], "position": [120], "ref": ["A"], "alt": ["G"],
                            "background_strain": ["s1"]})
    site = Site("c", 100, reference["c"][99], [CandidateAllele("A")], has_markers=True)
    estimate = _estimator(bam, markers).estimate(site)
    assert estimate.method == "LINKAGE" and estimate.status == "NoCall"
    assert estimate.predicted is None and estimate.n_reads == 0


def test_task_carries_nearby_data_only(low_mq_bam):
    bam, _ = low_mq_bam
    markers = pd.DataFrame({"contig": ["c"] * 3, "position": [50, 300, 3000],
                            "ref": ["A", "C", "G"], "alt": ["G", "T", "A"],
                            "background_strain": ["s1", "s2", "s1"]})
    estimator = _estimator(bam, markers)
    estimator.excluded_positions = {"c": np.array([90, 100, 700, 2000])}
    task = estimator._task(Site("c", 100, "A", [CandidateAllele("G")], has_markers=True))
    assert task.nearby_markers.index.tolist() == [50, 300]
    # The site itself is never in the excluded positions
    assert task.excluded_positions.tolist() == [90]
    depth_task = estimator._task(Site("c", 100, "A", [CandidateAllele("G")], has_markers=False))
    assert depth_task.nearby_markers is None


def test_settings_validation():
    with pytest.raises(ValueError):
        EstimatorSettings(multiallelic_prior=1.5)
    with pytest.raises(ValueError):
        EstimatorSettings(base_count_kind="medium")
    with pytest.raises(ValueError):
        AlleleFractionEstimator("x.bam", MarkerIndex(pd.DataFrame(
            columns=["contig", "position", "ref", "alt", "background_strain"])),
            EstimatorSettings(ReadFilters()), coverage_r=1.0)
