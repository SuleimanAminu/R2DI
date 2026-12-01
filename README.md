# R²DI

## Resolution–Responsiveness–Deployability–Intelligence

**R²DI: a representation-independent architecture for predictive ecological transition modelling in microbiomes**

Repository accompanying the manuscript submitted to **Bioinformatics**.

### Authors

**Suleiman Aminu**, AbdulAziz Ascandari, Morad M. Mohktar, Rachid Benhida, Rachid Daoud

### Manuscript

**Title:** R²DI: a representation-independent architecture for predictive ecological transition modelling in microbiomes

**Journal:** Bioinformatics  
**Status:** Manuscript Accepted (doi: https://doi.org/10.1093/bioinformatics/btag882)


---

## Overview

R²DI is a representation-independent computational architecture for predictive ecological transition modelling in microbiomes.

Rather than treating microbial communities exclusively as static compositional profiles, R²DI integrates probabilistic ecological-state modelling with controlled donor–recipient perturbation to characterize how ecological identity changes across a perturbation gradient.

The present study evaluates R²DI using two complementary genome-resolved biological representations:

- **Taxonomic representation:** 1,104 genome-resolved species
- **Functional representation:** 23 antimicrobial resistance–virulence (ARG–VF) mechanisms

Using the same predictive framework across both representations, R²DI quantifies:

- Ecological Transition Point (ETP)
- Minimal Detectable Contamination (MDC)
- Prediction entropy and uncertainty landscapes
- Canonical transition archetypes
- Directional transition asymmetry (ΔETP)
- Cross-representation transition concordance

## Repository purpose

This repository contains the analysis workflow used to generate the results reported in the associated **Bioinformatics** manuscript.

The repository is intended to provide a transparent and reproducible record of the analyses, including:

1. probabilistic ecological-state modelling and validation;
2. synthetic donor–recipient perturbation;
3. ETP, MDC and uncertainty estimation;
4. transition-archetype identification;
5. directional asymmetry analysis;
6. taxonomic–functional comparison;
7. balanced-bootstrap sensitivity analysis;
8. environmental sensitivity analysis; and
9. geographical-scale sensitivity analysis.

## Reproducibility

The analyses were implemented in **Python 3.11**. Fixed random seeds were used where applicable.

The complete analysis code used for the manuscript is provided in this repository. Software requirements and input-data specifications are documented separately.

## Data availability

The analyses use genome-resolved metagenomic representations derived from the previously established GRUMB urban microbiome resource.

Raw sequencing data are not redistributed through this repository. The original metagenomic datasets are publicly available through their respective repositories, as described in the associated manuscript and previous GRUMB publications.

## Citation
> Aminu S, et al. **R²DI: a representation-independent architecture for predictive ecological transition modelling in microbiomes.** *Bioinformatics*. [2026]. [doi: 10.1093/bioinformatics/btag882]



## Software archive

A versioned release of the analysis will be permanently archived in **Zenodo**.

**Archived release:** R²DI v1.0.0  
**Zenodo DOI:** [10.5281/zenodo.21890252](https://doi.org/10.5281/zenodo.21890252)

## License

R²DI analysis code is distributed under the **MIT License**.

## Contact

**Suleiman Aminu**  
University Mohammed VI Polytechnic, Morocco  
Email: suleiman.aminu@um6p.ma; saminu83@gmail.com
