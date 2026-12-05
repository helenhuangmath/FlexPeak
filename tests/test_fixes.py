"""Regression tests for the defects fixed in the 2026-12-05 review of 1.2.0:
the coverage cache (load options in the key, other inputs' caches, coarsened
loads), the control gate of ``diff``, a control with an empty chromosome, QC
values and grade, and several small edge cases."""

import dataclasses
import json

import numpy as np
import pytest

from flexpeak import CallParams, call_peaks, cli
from flexpeak.caller import _merge_close
from flexpeak.diff import DiffParams, differential_from_coverage
from flexpeak.io.load import cache_path, load_signal
from flexpeak.peaks import interval_overlap_bp, interval_total_bp, read_bed_intervals, read_nested_tsv
from flexpeak.qc.metrics import _grade, fragment_size_metrics
from flexpeak.scan import profile_bins
from flexpeak.signal.coverage import Coverage
from flexpeak.simulate import simulate, simulate_differential
from flexpeak.stats.nbtest import aggregate_nb_params, nb_neglog10_sf, poisson_neglog10_sf
from flexpeak.tune.sweep import pick_tuning_chroms

SIZES = {"chr1": 1_500_000, "chr2": 750_000}


@pytest.fixture(scope="module")
def mixed():
    return simulate(chrom_sizes=SIZES, n_narrow=15, n_broad=2, n_mixed=2,
                    dispersion=0.15, seed=103)


# -- coverage cache ------------------------------------------------------------

def test_cache_key_depends_on_the_load_options(tmp_path):
    f = tmp_path / "s.bam"
    f.write_bytes(b"x")
    a = cache_path(f, 25, None, tmp_path, {"mapq": 30, "n_jobs": 4})
    assert a == cache_path(f, 25, None, tmp_path, {"mapq": 30, "n_jobs": 1})   # speed only
    assert a != cache_path(f, 25, None, tmp_path, {"mapq": 10})
    assert a != cache_path(f, 25, None, tmp_path, {"mapq": 30, "keep_duplicates": True})
    # No options: the key of earlier versions, so their caches stay valid.
    assert cache_path(f, 25, None, tmp_path) == cache_path(f, 25, None, tmp_path, {})


def test_a_load_keeps_the_cache_of_another_file_with_the_same_name(tmp_path):
    pytest.importorskip("pyBigWig")
    from flexpeak.simulate import write_bigwig

    sim = simulate(chrom_sizes={"chr1": 300_000}, n_narrow=5, n_broad=0, n_mixed=0, seed=1)
    cdir = tmp_path / "cache"
    paths = []
    for rep in ("rep1", "rep2"):
        (tmp_path / rep).mkdir()
        paths.append(write_bigwig(tmp_path / rep / "aligned.bw", sim.treatment))
    load_signal(paths[0], bin_size=25, cache_dir=cdir)
    load_signal(paths[1], bin_size=25, cache_dir=cdir)
    assert len(list(cdir.glob("aligned.25bp.*.npz"))) == 2


# -- differential calling: the control gate -----------------------------------

@pytest.fixture(scope="module")
def dsim():
    return simulate_differential(chrom_sizes={"chr1": 2_000_000, "chr2": 1_000_000},
                                 n_shared_narrow=20, n_shared_broad=2,
                                 n_diff_narrow=16, n_diff_broad=4, seed=11)


def _recall(res, truth):
    return interval_overlap_bp(res.intervals(), truth) / max(interval_total_bp(truth), 1)


def test_control_gate_is_on_the_scale_of_rescaled_bigwig_input(dsim):
    """Samples in arbitrary (non-count) units are rescaled before testing; the
    control level has to follow, or the gate drops nearly every candidate."""
    def as_track(c, f=5.0):
        return Coverage(bins={k: (v * f).astype(np.float32) for k, v in c.bins.items()},
                        bin_size=c.bin_size, chrom_sizes=dict(c.chrom_sizes), is_count=False)

    reps_a = [as_track(r.rebin(100)) for r in dsim.reps_a]
    reps_b = [as_track(r.rebin(100)) for r in dsim.reps_b]
    ctrl = [as_track(c.rebin(100)) for c in dsim.controls]
    truth = dsim.truth_intervals()
    plain = differential_from_coverage(reps_a, reps_b, params=DiffParams())
    gated = differential_from_coverage(reps_a, reps_b, ctrl, ctrl, params=DiffParams())
    assert _recall(plain, truth) > 0.5
    assert _recall(gated, truth) > 0.8 * _recall(plain, truth)


def test_a_control_for_one_condition_still_gates(dsim):
    reps_a = [r.rebin(100) for r in dsim.reps_a]
    reps_b = [r.rebin(100) for r in dsim.reps_b]
    plain = differential_from_coverage(reps_a, reps_b, params=DiffParams())
    assert len(plain) > 10
    # A "control" that carries the samples' own peaks (the larger of the two
    # conditions in every bin) leaves few regions enriched over it: the gate
    # must drop calls whichever condition the control was given for.
    like = dataclasses.replace(reps_a[0], bins={
        c: np.maximum(reps_a[0].bins[c], reps_b[0].bins[c][: reps_a[0].bins[c].size])
        for c in reps_a[0].bins})
    for kw in ({"controls_a": [like]}, {"controls_b": [like]}):
        res = differential_from_coverage(reps_a, reps_b, params=DiffParams(), **kw)
        assert res.diagnostics["control_dropped"] > 0
        # (narrow regions partly survive: the control level is smoothed)
        assert len(res) < len(plain)


# -- background ---------------------------------------------------------------

def test_a_control_with_an_empty_chromosome_does_not_call_the_chromosome(mixed):
    ctrl = dataclasses.replace(mixed.control, bins=dict(mixed.control.bins))
    ctrl.bins["chr2"] = np.zeros_like(ctrl.bins["chr2"])
    peaks = call_peaks(mixed.treatment, ctrl, CallParams())
    called = sum(r.end - r.start for r in peaks.regions if r.chrom == "chr2")
    assert called < 0.3 * SIZES["chr2"]


# -- QC -----------------------------------------------------------------------

def test_nucleosome_signal_is_never_infinite():
    h = np.zeros(500)
    h[180:220] = 100.0                       # mono-nucleosomal fragments only
    m = fragment_size_metrics(h)
    assert m["nucleosome_signal"] is None
    json.dumps(m, allow_nan=False)
    grade, reasons = _grade(dict(m, assay="atac", frip=0.3, gini=0.7))
    assert any("no nucleosome-free fragments" in r for r in reasons)


def test_every_grade_can_be_reached():
    assert _grade({"frip": 0.30, "gini": 0.70})[0] == "A"
    assert _grade({"frip": 0.30, "gini": 0.40})[0] == "B"
    assert _grade({"frip": 0.10, "gini": 0.40})[0] == "C"
    assert _grade({"frip": 0.01, "gini": 0.10})[0] == "D"


def test_scan_profile_reports_the_median_of_the_bins():
    rng = np.random.default_rng(0)
    x = rng.poisson(6.0, 200_000).astype(np.float32)
    x[50_000:52_000] += 40.0
    assert profile_bins(x, 25).median == pytest.approx(float(np.median(x)))


# -- small edge cases ---------------------------------------------------------

def test_summits_survive_a_nested_tsv_round_trip(tmp_path, mixed):
    peaks = call_peaks(mixed.treatment, mixed.control, CallParams())
    assert any(r.n_subpeaks > 1 for r in peaks.regions)
    path = tmp_path / "p_peaks.nested.tsv"
    peaks.to_nested_tsv(str(path))
    back = read_nested_tsv(str(path))
    best = [max(r.subpeaks, key=lambda s: (s.neg_log10_p, s.fold_enrichment)).summit
            if r.subpeaks else r.summit for r in back.regions]
    assert [r.summit for r in back.regions] == best


def test_merge_close_joins_overlaps_at_gap_zero():
    assert _merge_close([(0, 10), (5, 20), (30, 40)], 0) == [(0, 20), (30, 40)]
    assert _merge_close([(0, 10), (12, 20)], 0) == [(0, 10), (12, 20)]
    assert _merge_close([(0, 10), (12, 20)], 2) == [(0, 20)]
    assert _merge_close([], 3) == []


def test_blacklist_may_be_space_delimited(tmp_path):
    f = tmp_path / "bl.bed"
    f.write_text("chr1 100 200\nchr2\t5\t50\textra\n")
    assert read_bed_intervals(f) == [("chr1", 100, 200), ("chr2", 5, 50)]


def test_tail_probabilities_accept_scalars():
    assert float(nb_neglog10_sf(0, 5.0, 0.1)) == 0.0
    assert float(nb_neglog10_sf(50, 5.0, 0.1)) > 3.0
    assert float(poisson_neglog10_sf(50, 5.0)) > 10.0
    arr = nb_neglog10_sf(np.array([0, 50]), np.array([5.0, 5.0]), 0.1)
    assert arr.shape == (2,) and arr[0] == 0.0


def test_region_rho_from_counts_uses_the_long_run_factor():
    mu = np.full(8, 10.0)
    counts = np.array([5, 6, 8, 12, 15, 14, 10, 6], dtype=float)
    d = counts - counts.mean()
    rho = float(np.dot(d[:-1], d[1:]) / (d * d).sum())
    _, a_counts = aggregate_nb_params(mu, 0.1, counts=counts)
    _, a_indep = aggregate_nb_params(mu, 0.1)
    var = lambda a: 80.0 + a * 80.0 ** 2                       # noqa: E731
    assert var(a_counts) == pytest.approx((1 + rho) / (1 - rho) * var(a_indep))


def test_more_than_three_tuning_chromosomes_can_be_picked():
    sizes = {f"chr{i}": 1000 * (20 - i) for i in range(1, 11)}
    cov = Coverage(bins={c: np.ones(s // 25, dtype=np.float32) for c, s in sizes.items()},
                   bin_size=25, chrom_sizes=sizes)
    assert len(pick_tuning_chroms(cov, 5)) == 5
    assert pick_tuning_chroms(cov, 3) == ["chr1", "chr6", "chr10"]
    assert pick_tuning_chroms(cov, 1) == ["chr1"]


@pytest.mark.parametrize("value", ["0.1", "a,b", "-1,0.5", "0.1,0.2,0.3"])
def test_bad_dispersion_pair_is_a_one_line_error(capsys, value):
    rc = cli.main(["callpeak", "-t", "missing.bam", "--no-tune", f"--dispersion={value}"])
    err = capsys.readouterr().err
    assert rc == 1 and "--dispersion" in err and "Traceback" not in err


def test_unknown_preset_message_is_plain_text(capsys):
    rc = cli.main(["callpeak", "-t", "missing.bam", "--no-tune", "--preset", "h3k9"])
    err = capsys.readouterr().err
    assert rc == 1 and "unknown preset 'h3k9'" in err and '"unknown' not in err
