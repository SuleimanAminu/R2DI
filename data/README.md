# R²DI Input Data

This directory documents the input data required to reproduce the R²DI analyses.

Raw metagenomic sequencing reads are not redistributed in this repository. The biological representations used by R²DI were derived from the previously established GRUMB urban microbiome resource, with original sequencing datasets available from their respective public repositories as described in the associated publications.

## Taxonomic representation

The taxonomic R²DI analysis uses a centred log-ratio (CLR)-transformed and batch-corrected genome-resolved species abundance matrix.

### `TPM_clr_batch_corrected_v1.csv`

Sample-by-species abundance matrix used for the taxonomic analysis.

- Rows: metagenomic samples
- Columns: genome-resolved species
- Values: CLR-transformed, batch-corrected abundance estimates
- Number of features used in R²DI: 1,104 species

## Sample metadata

### `Merged_metadata.csv`

Sample metadata associated with the taxonomic abundance matrix.

Metadata include the sample identifiers and geographical/environmental variables required for the R²DI analyses.

Country-level analyses include samples from:

- Benin
- Burkina Faso
- China
- Finland
- Singapore
- South Africa
- USA
- United Kingdom

The metadata are also used for the environmental sensitivity analysis and geographical-scale analysis.

## Functional representation

The functional R²DI analysis uses a sample-by-mechanism matrix derived from genome-resolved antimicrobial resistance and virulence annotations.

Only metagenome-assembled genomes carrying at least one antimicrobial resistance gene (ARG) and at least one virulence factor (VF) were retained.

Gene-level abundances were aggregated into higher-order resistance-associated, virulence-associated and hybrid mechanisms.

The final functional representation contains:

- 23 ARG–VF functional mechanisms

The functional matrix was CLR-transformed and batch corrected using the same technical covariates applied to the taxonomic representation.

## Data provenance

Genome reconstruction, taxonomic assignment and genome-level abundance estimation followed the previously published GRUMB workflow.

ARGs were annotated using the Resistance Gene Identifier (RGI) against CARD, and virulence factors were identified using DIAMOND against VFDB.

See the associated manuscript and cited GRUMB publications for complete upstream processing details.

## Reproducibility

The filenames expected by `analysis/R2DI_complete_analysis.py` should be retained when reproducing the analysis.

Additional intermediate files generated during the R²DI workflow are described in the analysis script.
