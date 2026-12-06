# Capacity-limited quantum observation of extra spatial dimensions

Code and data for the article *Capacity-Limited Quantum Observation of Extra
Spatial Dimensions* by Wahyu Rahmaniar (Institute of Science Tokyo). The
scripts reproduce every number quoted in the article and all of its figures.

<p align="center">
  <img src="figures/GA_extradim.png" width="760" alt="Graphical abstract: a detector confined at one point of a compact extra dimension sees only the bright mode; its outcomes enter a record of M bits; the record decides whether a signature is measurable, present in the detector but lost by the record, or indistinguishable.">
</p>

Some theories hold that space has more than three dimensions, the extra ones
curled up so small that everyday experience misses them. Any test of the idea
is made with instruments that live in our three dimensions, and every
conclusion they reach rests on a finite record of measurement outcomes. The
paper asks what such an observer can actually learn: whether it can tell that
extra dimensions exist, whether it can tell their directions apart, and
whether it can rebuild what happened inside them. The answer depends on four
things together: the spectrum of the extra dimensions, the way the detectors
couple to the field, the information the record keeps, and what can be
recovered from that record.

A detector confined to the three large dimensions couples to a Kaluza–Klein
field only through the bright modes, the combinations that are nonzero at its
position, and every conclusion it reaches passes through a finite record. The
code computes the detector response on M₄ × 𝕋ⁿ; the readout capacity of a
bank of detectors; the trace distance between the records expected with and
without *n* compact dimensions and the record size needed to tell them apart,
for records of raw outcomes and of the click count; the rank of the coupling
matrix, which fixes how many modes of a Kaluza–Klein level any set of
detectors leaves dark; and the fidelity with which a universal recovery map,
and the best recovery, reconstruct an emitted quantum from quantum records,
classical records, the click of the confined detector and the bright sector of
a coupling set.

## Layout

```
scripts/   code, with the precomputed results.json and data_fig*.npz
figures/   the graphical abstract; the figure scripts write Figs 1–8 here
```

| Script | Purpose |
|---|---|
| `field.py` | Kaluza–Klein spectra and multiplicities on 𝕋ⁿ, detector response, exact trace distance between *N*-run records |
| `capacity.py` | Readout capacity of a detector bank (Blahut–Arimoto) with its Fano lower bound; resolvability envelope |
| `recovery.py` | Petz, rotated Petz and universal recovery maps; four-qubit source; Kaluza–Klein emitter family with quantum label, classical label and click records; bright sector and coupling-matrix rank of a set of couplings; best recovery by the Reimpell–Werner iteration with a dual bound |
| `numerics.py` | Every quantitative result; writes `results.json` and the `data_fig*.npz` files of Figs 3–7 |
| `fig8data.py` | Comparison with existing methods; writes `data_fig8.npz` and the `comparison` entry of `results.json` |
| `figstyle.py` | Shared figure style (STIX fonts, colors, output paths) |
| `eqcheck.py` | Symbolic and numerical checks of the article's equations |
| `numcheck.py` | Checks every number in the article's LaTeX source against `results.json` (needs the source) |

| Figure | Script | Input | Content |
|---|---|---|---|
| 1 | `fig1.py` | none | Shadows and sections of a four-cube |
| 2 | `fig2.py` | none | Field, detector, record and reconstruction |
| 3 | `fig3.py` | `data_fig3b.npz`, `data_fig3c.npz`, `results.json` | Resolution against record capacity and detection against record size |
| 4 | `fig4.py` | `data_fig4.npz` | Four-qubit source: recovery, and one shadow from two resolutions of the unresolved qubit |
| 5 | `fig5.py` | `data_fig5.npz`, `results.json` | Response of a confined detector for *n* = 0, 1, 2, 3 |
| 6 | `fig6.py` | `data_fig6.npz` | Observability map over probe energy and record size, for records of raw outcomes and of the click count |
| 7 | `fig7.py` | `data_fig7.npz` | Reconstruction of a quantum emitted into the first Kaluza–Klein level from quantum, classical and click records |
| 8 | `fig8.py` | `data_fig8.npz` | Comparison with existing methods and with the best coherent recovery |
| GA | `graphical_abstract.py` | none | Graphical abstract |

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2 and
SymPy 1.14.0. NumPy 2.0 or later is required.

## Reproducing the article

Scripts can be run from any directory. Data files go beside the scripts;
figures go into `figures/`. The repository holds the graphical abstract
alone; the figure scripts produce Figs 1–8 of the article.

```bash
cd scripts
python field.py && python capacity.py && python recovery.py   # self-tests
python numerics.py       # results.json and data_fig*.npz (about 4 min)
python fig8data.py       # data for Fig. 8 (about 15 s)
for i in 1 2 3 4 5 6 7 8; do python fig$i.py; done
python graphical_abstract.py
python eqcheck.py        # exit code 1 on any failure
```

`results.json` and the `data_fig*.npz` files are included, so the figure
scripts also run without the two data steps. `fig8data.py` reads the output of
`numerics.py`, so it runs second; its sampling uses a fixed seed, so a rerun
gives the same numbers.

`numcheck.py` needs the article's LaTeX source, either as `aop-extradim.tex` at
the repository root or as an argument:

```bash
python numcheck.py path/to/aop-extradim.tex
```

## Units and parameters

ħ = c = 1. Lengths are in units of the compactification radius *R* and
energies in units of 1/*R*. The parameters used throughout are stored in
`results.json` under `params`: coupling *g*² = 3.5 × 10⁻⁴, switching time
*T* = 5*R*, run budget ν<sub>max</sub> = 10⁸, readout error 10⁻³ and target
trace distance Δ\* = 0.9.

## Citation

If you use this code, please cite the article; full citation details will be
added on publication. `CITATION.cff` describes the software.
