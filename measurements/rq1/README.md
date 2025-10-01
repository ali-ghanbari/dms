# Using Fourier Analysis and Mutant Clustering to Accelerate DNN Mutation Testing (Replication Package)

This folder contains all our measurements for RQ1.
This folder has the following general structure.
```text
.
├── fcnn-*
│   └── run-*
│       └── alt
└── monotonicity_plots

```

`run-*` folders contain all the raw measurements for all models across 5 runs for different linkage threshold and data sampling rate values.
The sub-folder `monotonicity-plots` contains plots for the data.
`alt` sub-folders contains measurements of the sizes of the `killingLabel` set as defined in Section II.A of the paper.
The file `alternative-analysis.csv` contains detailed statistical analysis of these data.
Specifically, in addition to the discussion made in RQ1, we conducted a Spearman correlation analysis between the coarse-grain measure (mutation score error) and the fine-grain measures (MAE and RMAE) across all runs, linkage thresholds, and x values.
We found very strong and statistically significant positive correlations (ρ = 0.965, p < 10<sup>-128</sup> for mutation score error vs. MAE; ρ = 0.969, p < 10<sup>-133</sup> for mutation score error vs. RMAE), confirming that global deviations in mutation scores mirror fine-grained deviations at the mutant level. Because mutation score error is very strongly and positively correlated with both MAE and RMAE, the region [0.26,0.56], which we identified as yielding ≤5% mutation score error, can also be expected to exhibit the lowest MAE and RMAE.
Lastly, `distribution.pdf` plots distribution of mutation score error vs. mutant reduction rates, supporting the discussion in RQ1: the majority of data points corresponding to ≤5% mutation score error fall in the range [0.26, 0.56], and those that fall in [0, 0.26) or (0.56, 1) ranges correspond to either less than 10% speed-up or greater than 5% loss.