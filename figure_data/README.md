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

## Provenance and numerical caveats

1. The Figure 5b caption specifies `10^4` coefficient perturbations per noise level and reports the lowest accuracy. Each of the six files in `full_gaussian/` contains more than 40,000 rows per noise level. Their model sizes and high-noise curve endpoints match the paper, but the surviving files do not establish which 10,000 samples were used for the published plot. The old notebook refers to a missing `repeat-noise/` directory. The `ricky` commit's `scripts/noise_plot.py` can read the Gaussian results, but it defaults to five model sizes, while the published figure shows three; it cannot be confirmed as the final plotting script. The files in `historical_archive/guass-noise/` and `uniform-noise/` are other historical runs and cannot replace the six complete files.
2. The local Figure 5a workbook has a different hash from the original `tjr` workbook. Its hidden-node counts match the paper's horizontal-axis groups: `64/144/256`, `320/640/768`, and `1280/1536/1792`. The `tjr` version is retained for provenance comparison; the match of the full plotted values has not been established solely from the horizontal axis.
3. The three-run CSV files for Tables 1 and 2 must not be treated as the final published tables. For CIFAR-10 MLP(CMTD), Table 1 prints `38.99%`, whereas the historical CSV has a three-run mean of `32.98%`; no raw experimental row directly supporting `38.99%` has been found. Table 2 prints `40.02%` for the same model, whereas the historical mean is `35.63%`. For the FashionMNIST and CIFAR-10 B-spline models in Table 1, the printed parameter counts are `1,219,584` and `20,462,592`, versus `1,422,848` and `23,873,024` in the historical CSV. Some historical KANalogue rows also differ from the paper; the printed KANalogue rows agree with the Figure 4 CSV files.
4. `fig4/upstream_training_summaries/` and `tables/other_plot_result_sources/` are supporting historical records, not sole numerical sources for the published figures and tables.

`tables/published_values.json` contains transcribed printed values, **not** experimental means recalculated from the archived CSV files. When citing results, use the paper's printed values and retain the caveats above. When redrawing a figure, read the corresponding original CSV file or workbook.
