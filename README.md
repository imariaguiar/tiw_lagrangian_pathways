# Lagrangian Pathways Induced by Tropical Instability Waves in the Atlantic Ocean

This repository contains the code, results, and supplementary materials for the upcoming article titled "Lagrangian Pathways Induced by Tropical Instability Waves in the Atlantic Ocean," which is in submission process to Journal of Geophysical Research.

The article investigates how Tropical Instability Waves (TIW) influence the trajectories of Lagrangian drifters in the surface of Tropical North Atlantic Ocean.

## Repository Structure

- **`trajectories_files/`**  
  Contains the particle trajectory output files, both with TIW-induced velocity signals (original) and with the TIW signal filtered out. These files are used to compare particle pathways under the two scenarios.

- **`figures/`**  
  Contains the code used to generate all the figures presented in the paper.

- **`filter/`**  
  Contains the code used to filter the TIW signal out of the velocity fields, isolating the mean flow from the TIW-related variability.

- **`qg_velocities/`**  
  Contains the code used to compute the quasi-geostrophic (QG) velocities from the filtered fields.

- **`02_simu_TIWs_pathways.py`**  
  Main script used to run the particle-tracking simulations with [OceanParcels](https://oceanparcels.org/), generating the Lagrangian trajectories analyzed in the study.

## Citation

If you use this code or data, please cite the corresponding article (citation details to be updated upon publication).
