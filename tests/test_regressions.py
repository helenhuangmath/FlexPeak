"""Regression tests for errors found by running every command end to end:
option validation, the QC report of an empty call set, BED12 validity, the
background autocorrelation estimate, the focal pass of the h3k27ac preset,
the covariate path and the wording of the tuning report."""

import json
import warnings

import numpy as np
import pytest

from flexpeak import CallParams, call_peaks, cli, preset_params, tune
from flexpeak.peaks import _bed12_blocks
from flexpeak.qc.metrics import format_qc, qc_metrics
from flexpeak.simulate import simulate, write_bam
from flexpeak.stats.nbtest import background_rho

SIZES = {"chr1": 1_500_000, "chr2": 750_000}


@pytest.fixture(scope="module")
def mixed():
    return simulate(chrom_sizes=SIZES, n_narrow=15, n_broad=2, n_mixed=2,
                    dispersion=0.15, seed=103)


@pytest.fixture(scope="module")
def null():
    return simulate(chrom_sizes=SIZES, n_narrow=0, n_broad=0, n_mixed=0, seed=105)


# -- background autocorrelation ----------------------------------------------

def _five_bin_fragments(lam, rng):
    """Counts of fragments that each cover five bins: lag-1 correlation 0.8."""
    cs = np.concatenate([[0.0], np.cumsum(rng.poisson(lam).astype(float))])
    return (cs[5:] - cs[:-5])[: lam.size - 5]


def test_background_rho_is_unbiased_and_ignores_signal():
    rng = np.random.default_rng(7)
    n, mean = 400_000, 4.0
    lam = np.full(n + 5, mean / 5)
    clean = _five_bin_fragments(lam, rng)
    for s in rng.integers(0, n - 20, n // 400):  # 5% of the bins in 10x peaks
        lam[s:s + 20] = 10 * mean / 5
    with_peaks = _five_bin_fragments(lam, rng)
    mu = np.full(n, mean)
    r_clean, r_peaks = background_rho(clean, mu), background_rho(with_peaks, mu)
    assert abs(r_clean - 0.8) < 0.05
    assert abs(r_peaks - r_clean) < 0.05


def test_background_rho_of_independent_bins_is_zero():
    rng = np.random.default_rng(8)
    c = rng.poisson(3.0, 200_000).astype(float)
    assert abs(background_rho(c, np.full(c.size, 3.0))) < 0.02


# -- focal pass and covariates -----------------------------------------------

def test_h3k27ac_preset_runs_the_focal_pass(mixed):
    res = call_peaks(mixed.treatment, mixed.control, preset_params("h3k27ac"),
                     return_details=True)
    assert "focal" in res.diagnostics


def test_covariate_correction_runs(mixed):
    rng = np.random.default_rng(9)
    cov = {c: {"gc": rng.uniform(0.3, 0.6, a.size)} for c, a in mixed.treatment.bins.items()}
    res = call_peaks(mixed.treatment, mixed.control, CallParams(bin_size=25),
                     covariates=cov, return_details=True)
    assert res.background.covariate_coef is not None
    assert len(res.peaks) > 0


# -- QC of an empty call set -------------------------------------------------

def test_qc_of_an_empty_call_set_is_finite(null):
    peaks = call_peaks(null.treatment, null.control, preset_params("tf"))
    peaks.regions = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        m = qc_metrics(null.treatment, peaks, null.control, segment_bin_size=100)
    assert m["single_bin_fraction"] == 0.0
    json.dumps(m, default=str, allow_nan=False)
    assert "nan" not in format_qc(m).lower()


def test_callpeak_on_a_null_sample_writes_strict_json(tmp_path, null):
    bam = write_bam(str(tmp_path / "null.bam"), null.treatment, seed=1)
    out = tmp_path / "out"
    assert cli.main(["callpeak", "-t", bam, "-n", "n", "--outdir", str(out), "--preset", "tf",
                     "--no-tune", "--no-cache", "--quiet"]) == 0

    def reject(token):
        raise AssertionError(f"non-finite value {token} in the QC JSON")

    with open(out / "n_qc.json") as fh:
        json.load(fh, parse_constant=reject)


# -- option validation -------------------------------------------------------

@pytest.mark.parametrize("command, option, value", [
    ("callpeak", "--qvalue", "1.5"),
    ("callpeak", "--hmm-fit-fraction", "0"),
    ("callpeak", "--bin-size", "-5"),
    ("callpeak", "--windows", "abc"),
    ("callpeak", "--tune-chroms", "0"),
    ("callpeak", "--threads", "-1"),
    ("scan", "--scan-bins", "0"),
    ("diff", "--qvalue", "0"),
])
def test_bad_option_values_fail_with_the_option_named(capsys, command, option, value):
    inputs = (["-a", "a.bam", "-b", "b.bam"] if command == "diff" else ["-t", "missing.bam"])
    assert cli.main([command] + inputs + [option, value]) == 1
    err = capsys.readouterr().err
    assert option in err and "Traceback" not in err


def test_missing_blacklist_fails_before_the_inputs_are_read(capsys):
    assert cli.main(["callpeak", "-t", "missing.bam", "--blacklist", "no_such_list.bed"]) == 1
    err = capsys.readouterr().err
    assert "no_such_list.bed" in err and "loading treatment" not in err


def test_scan_says_which_options_it_ignores(tmp_path, mixed, capsys):
    bam = write_bam(str(tmp_path / "m.bam"), mixed.treatment, seed=1)
    assert cli.main(["scan", "-t", bam, "--chroms", "chr1", "--bin-size", "50",
                     "--no-cache"]) == 0
    assert "--chroms, --bin-size are ignored by scan" in capsys.readouterr().err


# -- BED12 -------------------------------------------------------------------

def _check_blocks(start, end, blocks):
    assert blocks[0][0] == start and blocks[-1][1] == end
    assert all(e > s for s, e in blocks)
    assert all(a[1] <= b[0] for a, b in zip(blocks, blocks[1:]))


def test_bed12_blocks_span_the_record():
    _check_blocks(100, 900, _bed12_blocks(100, 900, []))
    _check_blocks(100, 900, _bed12_blocks(100, 900, [(300, 400), (600, 700)]))
    _check_blocks(100, 900, _bed12_blocks(100, 900, [(100, 400), (350, 900)]))
    _check_blocks(100, 900, _bed12_blocks(100, 900, [(600, 950), (50, 200)]))
    assert _bed12_blocks(100, 900, [(300, 400)]) == [(100, 101), (300, 400), (899, 900)]


def test_nested_bed_is_valid_bed12(mixed):
    peaks = call_peaks(mixed.treatment, mixed.control, preset_params("h3k27me3"))
    lines = [l.split("\t") for l in peaks.to_bed12().splitlines()]
    assert len(lines) == len(peaks) > 0
    for f in lines:
        assert len(f) == 12
        start, end, n = int(f[1]), int(f[2]), int(f[9])
        sizes = [int(v) for v in f[10].split(",")]
        starts = [int(v) for v in f[11].split(",")]
        assert len(sizes) == len(starts) == n
        _check_blocks(start, end, [(start + s, start + s + w) for s, w in zip(starts, sizes)])


# -- tuning report -----------------------------------------------------------

def test_tuning_report_without_replicates_says_so(mixed):
    res = tune(mixed.treatment, mixed.control, base=CallParams(bin_size=25),
               grid={"min_fold": (1.2, 1.5)})
    assert not res.has_replicates
    report = res.report()
    assert "reproducibility n/a" in report and "reproducibility 0.000" not in report
