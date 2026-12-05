# Tutorial: A Tiny Reproducible FlexPeak Run

This tutorial uses synthetic data generated from a fixed seed, so it is small,
fast, and self-contained. An example on public data,
[`examples/geo_h3k9me3.py`](https://github.com/helenhuangmath/FlexPeak/blob/main/examples/geo_h3k9me3.py), downloads its GEO input
on demand (see the last two sections).

## Install

```bash
cd /path/to/FlexPeak
pip install -e ".[figures,fast]"
```

Use `python -m flexpeak.cli` anywhere below if `flexpeak` is not on your `PATH`.

## Run

```bash
python examples/tutorial_simple.py
```

The script creates one mixed synthetic sample with known truth, calls peaks, and
writes outputs under `examples/tutorial_out/`:

```text
examples/tutorial_out/
  tutorial_mixed_peaks.narrowPeak
  tutorial_mixed_peaks.broadPeak
  tutorial_mixed_nested.bed
  tutorial_mixed_peaks.nested.tsv
  tutorial_mixed_qc.txt
```

`tutorial_mixed_peaks.nested.tsv` is the native format. It preserves the
parent/child relationship between broad regions and nested sub-peaks, so it is
the file to use when re-running QC or figures later.

## Inspect QC

```bash
cat examples/tutorial_out/tutorial_mixed_qc.txt
```

Read these rows first:

- `regions`, `domains`, and `subpeaks`: the shape of the call set.
- `genome fraction`: how much territory was called.
- `FRiP`: fraction of signal inside called regions.
- `width bimodality`: whether widths look like one population or a mixed
  narrow/broad sample.

## Redraw Figures

```bash
flexpeak stats \
  -p examples/tutorial_out/tutorial_mixed_peaks.nested.tsv \
  --outdir examples/tutorial_out/figures
```


## Figures From Real Data

[`examples/geo_h3k9me3.py`](https://github.com/helenhuangmath/FlexPeak/blob/main/examples/geo_h3k9me3.py)
calls peaks on a public H3K9me3 bigWig (GEO GSE285245, mm10, chr19). The
bigWig, the coverage cache and the results are written to `examples/geo_out/`,
which is not version-controlled. Regenerate the figure below with:

```bash
python examples/geo_h3k9me3.py --quick --keep-figures
```

The one-page summary shows counts, region widths, fold enrichment, significance
and calls per chromosome. H3K9me3 gives mostly broad domains of a few kb.
Because the input is a bigWig rather than raw counts, the q-values are
approximate.

![Summary of the chr19 H3K9me3 call set](figures/tutorial/geo_h3k9me3_chr19_summary.png)

## Signal Tracks With Calls

[`examples/locus_tracks.py`](https://github.com/helenhuangmath/FlexPeak/blob/main/examples/locus_tracks.py)
draws the signal at a locus with the called regions and sub-peaks under it,
one panel per track. The example below uses five pooled CUT&RUN bigWigs from
the same GEO series (GSE285245, mm10).

Download the tracks and call peaks on chr1 and chr11 with the quick scan,
which picks the settings for each mark:

```bash
GEO=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE285nnn/GSE285245/suppl
for m in CTCF H3K4me3 H3K27ac H3K27me3 H3K9me3; do
  curl -O "$GEO/GSE285245_pool_${m}_Cl13.bw"
  flexpeak callpeak -t GSE285245_pool_${m}_Cl13.bw --chroms chr1,chr11 \
      --quick --outdir calls_$m -n ${m}_Cl13
done
```

Then draw the loci. Each `--track` takes a label, a bigWig, a region file and
a sub-peak file; each `--locus` takes a name, the gene span and a flank in bp:

```bash
T=()
for m in CTCF H3K4me3 H3K27ac H3K27me3 H3K9me3; do
  T+=(--track $m GSE285245_pool_${m}_Cl13.bw \
      calls_$m/${m}_Cl13_peaks.broadPeak calls_$m/${m}_Cl13_peaks.narrowPeak)
done
python examples/locus_tracks.py --out tracks --prefix marks "${T[@]}" \
    --locus Pdcd1 chr1:94038305-94052553 25000 \
    --locus Tcf7 chr11:52252000-52283000 25000
```

The same command line and the same model handle all five marks. At *Pdcd1*,
CTCF gives isolated peaks of a few hundred bp, while H3K4me3 and H3K27ac each
give one region over the gene with the individual summits reported as
sub-peaks inside it. H3K27me3 gives broad domains on either side of the gene.

![Five marks at Pdcd1 with called regions and sub-peaks](figures/tutorial/marks_Pdcd1.png)

At *Tcf7* the H3K27me3 domain runs across the gene body and beyond the
window, and the active marks give separate, shorter regions.

![Five marks at Tcf7 with called regions and sub-peaks](figures/tutorial/marks_Tcf7.png)

The input is normalised signal, not read counts, so the q-values behind
these calls are approximate; start from BAM files when they are available.
