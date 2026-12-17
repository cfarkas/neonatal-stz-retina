# Study data, provenance and interpretation

## Record and inputs

[Zenodo record 25198163](https://zenodo.org/records/25198163) contains
the original measurements and frozen analysis. The dataset was published
on 17 December 2026 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Please credit Matías A. Carrillo-Muñoz, Carlos Farkas and Lorena Mardones,
cite the [DOI](https://doi.org/10.5281/zenodo.25198163) and indicate any changes.
The [transport manifest](transport_manifest.json) lists exact sizes and
SHA-256 checksums. The [analysis input list](analysis/scripts/setup/figure_inputs.csv)
identifies the 108 uncompressed inputs.

| Files | Role |
| --- | --- |
| 27 microscopy ZIPs | Each contains one original Leica LIF under its study path. |
| retina_inputs.zip | Physiology tables, earlier pre-correction copies, correction history, protocol source, imaging registry, masks and annotation decisions |
| retina_analysis.zip | Pinned workflow, study metadata, script inputs and reference results |
| README.txt and SHA256SUMS | Extraction instructions and integrity checks |

A full build uses the frozen registry and the saved annotation decisions.
The other microscopy experiments, superseded exports and thesis files
are outside the scope of this paper.

## Cohort and endpoints

- Figure 1I counts all 22 exposed mice including 2B4 and 4B1. Those two mice
  remain outside the main individual comparison. Two controls, 11A1 and
  11A2, exceeded the threshold on one visit. A high reading does not show
  continuous hyperglycaemia.
- The main comparison uses 16 controls, 16 DM2 and four DM1 mice. DM is
  the study database code for DM2. Diet, age at sampling, sex distribution
  and length of follow-up differ between groups. The diet comparison is
  observational. A glucometer reading of 600 mg/dL is at the upper limit.
- Intake uses cage means in g or mL per mouse per day. Six control and five
  DM2 cages enter the comparison. Mixed cages 2B and 3C are classified as
  controls. One DM1 cage is shown descriptively. Cage 6B is omitted.
- The [membership table](figures/supplementary_tables/figure_membership.csv)
  maps panels to their contributing animals or cages. The [assay flags](figures/supplementary_tables/lipid_quality_flags.csv)
  include four plotted animals whose reported LDL exceeds total cholesterol.
  Retain the recorded values pending verification against the assay sheets.

## Image analysis

The 27 acquisitions include fellow eyes, excluded sections and additional
samples processed during quantification. Twelve sections come from saline
eyes of the six mice in Figure 2. Ten maps include all five layers and nine
give measurable GCL–ONL spans. Only the six mice count as independent units.

A reviewer saw marker channels as well as DAPI for the ten complete maps.
The workflow uses reviewer decisions in preference to automated suggestions.
Thresholds for a channel are estimated within mouse and antibody panel,
using both eyes where available. Only saline eyes supply the reported
measurements. The normalised profiles assign ten depth bins to every layer.
These bins have equal display width regardless of physical thickness.

The 4A3 GLUT1 tile has a partial ONL map. The 5B2 GLUT8 section was excluded
and the reason needs documentation. No nuclei were detected in the mapped
5B2 GLUT1 ONL. The 4A1 GLUT1 map did not yield a full edge-safe span. The
2A1 GLUT8 image differs in laser setting and contributes to the quantitative
profile, but it was omitted from the example images.

The public copy of the laminar section table uses a generic reviewer label.
The raw build checks that table against the original reference from the data
record. A difference in the reviewer field is expected when comparing those
two files. This label has no role in the numerical results.
