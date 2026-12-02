# Attribution and license status

No open-source license is granted by this repository at present. Source and data attributions below remain applicable.

## Experimental values

- Qiao, Y. and Argon, A. S. (2003), *Cleavage cracking resistance of high angle grain boundaries in Fe–3%Si alloy*, Mechanics of Materials 35, 313–331. [DOI:10.1016/S0167-6636(02)00284-3](https://doi.org/10.1016/S0167-6636(02)00284-3). `data/experiments/fe_si_qiao_argon_2003.csv` and `fe_si_specimen/model/specimens.csv` transcribe the measured tilt, twist and normalized crossing toughness of its Table 2.
- Qiao, Y. (2002), *Roles of grain boundaries in cleavage cracking and thermal crack arrest experiments in iron-silicon alloy*, PhD thesis, Massachusetts Institute of Technology. The initial crack length of specimen 4 in `fe_si_specimen/model/specimens.csv` is taken from it.

These are attributed numerical transcriptions. No article text or figures are redistributed.

## Methods

The particle merging construction used for comparison follows the polycrystal lattice particle model of Chen, Jiao and Liu (2015), *Materials Science and Engineering: A* 631, 173–180. The separation-work matching of the merged bonds is implemented in `src/lpm_fracture/_core/energy_matching.py`.

## Dependencies

NumPy, SciPy and Numba, Intel oneMKL, OpenMP runtimes, C compilers and the NVIDIA driver and NVRTC libraries are obtained separately under their own licenses. No third-party binary library is included.
