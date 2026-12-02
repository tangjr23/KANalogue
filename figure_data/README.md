# KANalogue Original Paper: Figure and Table Data

This directory collects surviving data for Figures 4 and 5 and Tables 1 and 2 of the KANalogue paper. The original files were copied byte for byte. `source_manifest.json` records each file's provenance, tracking status in its source repository, size, and SHA256 hash. The printed table values were transcribed separately into `tables/published_values.json`. The collection contains 110 original files totaling 158,056,125 bytes; every source and destination file was checked for matching size and SHA256 hash, and the source Git tracking status was verified.

## Completeness of the source workspace

Before this collection was imported into GitHub, the local KANalogue workspace already contained six Git-tracked CSV files for the Figure 4 basis-combination results. It also contained six historical three-run CSV files for Tables 1 and 2, a local Figure 5a workbook, the paper PDF, and some noise results as untracked files. A checkout of the Gitee `ricky` branch alone lacked the historical plotting notebooks, Figure 4 plotting CSV files, and Table 1/2 summaries; it did contain the full Gaussian noise data for Figure 5b. The six local historical Table 1/2 CSV files are byte-identical to their Git-tracked counterparts on the `tjr` branch.

## Sources

- `gitee_ricky`: the `ricky` branch of [JohnnyAD/kanalogue_code](https://gitee.com/JohnnyAD/kanalogue_code), commit `97d10d595c0167b11f4a805b1eb6e28838725c5d`. This supplies the newer code, device curves, and full Gaussian perturbation results relevant to Figure 5b.
- `gitee_tjr`: the `tjr` branch of the same Gitee repository, commit `aaa4b581cea602092a8fa88f4658f5b585731661`. This supplies historical plotting notebooks, Figure 4 data, Figure 5a workbooks, and three-run summaries for Tables 1 and 2.
- `local_archive`: the previously organized local KANalogue workspace. This supplies the paper PDF, the local workbook whose horizontal-axis values better match Figure 5a, and appendix plotting data. The workbook and PDF were not tracked in that source workspace.

This directory has no Git metadata of its own; in this GitHub copy it is tracked by the enclosing repository. The `source_git_tracked` field in `source_manifest.json` describes the **source file**, not its tracking status in this GitHub repository.

## Main figures and tables

| Paper item | Data | Coverage and limitations |
| --- | --- | --- |
| Figure 4b-g | Six CSV files in `fig4/ablation_data/` | Each of the three datasets has a fixed-architecture result and an approximately equal-parameter result. Each file covers all 15 nonempty basis-function combinations. The 12 KANalogue accuracy entries in Tables 1 and 2 can be matched to these files. |
| Device basis functions in Figure 4 | Twelve CSV files in `fig4/device_curves/` | Sample points, spline knots, and coefficients for four devices, from `ricky`. Figure 4a is a workflow schematic. |
| Figure 5a | `fig5a/published_plot_workbook/samenode-new.xlsx` | Contains 63 plotting points. Its nine hidden-node counts on the horizontal axis match the paper. Two different historical workbooks are retained in `tjr_original_workbook/` and `plot_result_workbook/`; they are not interchangeable. |
| Figure 5b | `fig5b/full_gaussian/scale-{small,mid,large}/{MNIST,FMNIST}/gauss_noise.csv` | Six complete raw files tracked on `ricky`. Their model parameter counts and lowest accuracies at the high-noise end are consistent with the published curves. |
| Tables 1 and 2 | `tables/published_values.json`, `tables/three_run_archive/`, and `fig4/ablation_data/` | The JSON file transcribes all 36 printed rows. The three-run CSV files are historical experimental summaries. The printed KANalogue rows were cross-checked against the Figure 4 CSV files. |
| Appendix hyperparameter plots | `appendix/hyper_data_local/` | Thirty-five local CSV files retained for later appendix plotting; they were not checked against every individual appendix figure in this collection. |

The four notebooks in `notebooks/` came from the `tjr` branch. `notebooks/local_uncommitted_changes.patch` separately preserves historical uncommitted plotting changes.
