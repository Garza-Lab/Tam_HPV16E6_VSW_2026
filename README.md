# Tam_HPV-16E6_VSW_2026
Code and data accompanying **"Chemical Similarity Analysis of a Structure-Based Virtual Screening Identifies a Dihydrobenzo[h]quinazolinyl-Pyrazole Carboxamide Scaffold Targeting HPV-16 E6"** by Ian Tam, Andrew Chung, Liam Kwak, and Roberto Garza-López (Pomona College).
- Paper: Tam, I.; Chung, A.; Kwak, L.; Garza-López, R.A.; _ChemRxiv_ 2026. https://doi.org/10.26434/chemrxiv-2026-64n5z.
- Trajectories: Zenodo, _to be uploaded._

## Repository Contents
- `analysis/analyze_trajectories.py`: Script for creating time-series and kernel density estimate plots for Figures 8, 9, S1, and S2.
- `analysis/analyze_vsw.ipynb`: Script for dimension reduction of virtual screening outputs for Figure 4.
- `data/mmgbsa/`: .CSV files of MM/GBSA energy predictions for each replicate trajectory, named `{compound}_mmgbsa_{replicate}.csv`.
- `data/rmsd/`: .DAT files of ligand-protein RMSD for each replicate trajectory, named `{compound}_rmsd_{replicate}.dat`.
- `data/vsw/`: .CSV files of docking scores and MM/GBSA predictions for controls and hits.

## Trajectories
Trajectories are archived in Zenodo.
