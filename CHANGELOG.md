# Changelog

## 1.2.0 — corrections

Changes that alter calls:

- The background lag-1 autocorrelation, which scales every region p-value,
  is estimated on pairs of adjacent bins outside signal, with signal masked
  on the smoothed fold over background. The previous rule (drop bins above
  the 90th percentile, then correlate neighbours of the compacted array)
  read a true 0.5 as 0.41–0.45 on clean background and rose with the amount
  of signal in the library.
- The focal pass now also runs when the narrowest background window equals
  the widest focal window (10 kb), so `--preset h3k27ac` and mixed marks the
  quick scan places at 10 kb get it, as documented.
- The footprint of a focal hit ended one segmentation bin too far to the
  right; it now ends with the window of the last significant centre.
- A control with no signal on a chromosome (chrY of a female input, an
  uncovered contig) no longer sets that chromosome's background to the
  minimum, which called every covered bin; the treatment's own local
  background is used there. A control shorter than the treatment is
  extended with its last value instead of wrapped around.
- `flexpeak diff` with bigWig input and controls: the control level is put
  on the scale of the rescaled samples (it sat several-fold too high and
  the gate dropped real regions). A control given for one condition only
  now gates both conditions instead of none.
- A BAM requested at a coarser bin size than an existing cache is read
  again instead of summed from the finer cache, so the counts no longer
  depend on which caches exist. A bigWig is still coarsened from the finer
  cache, now as the mean of the finer bins, which is what a fresh load
  returns (it was their sum).
- `--segment-dispersion` is honoured when the segmentation bin equals the
  reporting bin (it was written to the header but not used).

Fixes that do not alter calls:

- The coverage cache is keyed on the load options: a run with another
  `--mapq` is no longer served the coverage of the first. Loading a file
  no longer deletes the cache of another file with the same name in a
  shared `--cache-dir`. `flexpeak diff` passes `--no-cache`, `--cache-dir`
  and `--mapq` to its quick scan.
- QC: the nucleosome signal of a library with no nucleosome-free fragments
  is reported as missing instead of infinity, which failed the write of
  `<name>_qc.json` after a finished call; grade A can be reached (two
  components of two points each; the threshold was five).
- `flexpeak scan` reports the median of the bins (it reported the median of
  the last smoothed track).
- The summit of a region read back from `<name>_peaks.nested.tsv` is that
  of its most significant sub-peak, as when it was called.
- Blacklists may be space-delimited; covariates undefined in a bin leave
  its background unchanged instead of NaN; a zero-length chromosome is
  skipped; overlapping focal intervals are merged at `focal_gap_bins` 0.
- `flexpeak diff --quiet` is quiet; an unwritable output directory and a
  malformed `--dispersion` end in a one-line error.
- `--tune-chroms` above 3 is honoured.
- A stale duplicate of the functions in `stats/nbtest.py` was removed;
  `flexpeak.qc` is a regular package; project URLs added to the metadata.

- A run with no regions writes valid JSON (`single_bin_fraction` 0, not NaN).
- Option values are range-checked and fail with a one-line error naming the
  option; `scan --scan-bins 0` no longer ends in a traceback.
- `--blacklist` and `--tss` are checked before the inputs are loaded.
- `<name>_nested.bed` is valid BED12: blocks are sorted, do not overlap and
  span the record (1 bp anchor blocks at uncovered edges).
- `scan`, `tune` and `qc` name the shared options they ignore.
- The tuning report prints "reproducibility n/a" when no replicates were given.
- Documentation and help text corrected: tuning selection (plateau for grids
  of up to 8 settings, best evaluated setting otherwise), the cap on the
  segmentation bin, preset-dependent defaults, the FDR scope of `diff`, the
  coverage cache of commands other than `callpeak`, the scan description.
- LICENSE file added (MIT); unused `report` extra removed; tests no longer
  ignore RuntimeWarnings; regression tests added.
- Benchmark tables regenerated with this version.
- Figures added to the tutorial (signal tracks with calls on public data),
  the benchmark page and the README; the benchmark page gains run details.

## 1.1.0 — improve-algorithm-speed

- Parallelize chromosome-level background fitting and peak calling, with
  segmentation caches reused across workers and tuning runs.
- Improve sparse-library background estimation and ATAC peak calling; add
  configurable dispersion trends and HMM fitting on a fraction of the data.
- Reduce coverage-cache storage, reuse whole-genome caches for chromosome
  subsets, and remove run caches by default (`--keep-cache` retains them).
- Expand ATAC quality control, including TSS enrichment, and provide a
  single-page QC figure by default with `--figures`.
- Refresh the README, algorithm documentation, tutorial, and benchmark
  material; move the GEO example into `examples/` and remove cluster-specific
  scripts and generated experimental-data figures from the package repository.
- Add regression coverage for sparse libraries, parallel calling, cache
  handling, HMM fitting, and QC output.
