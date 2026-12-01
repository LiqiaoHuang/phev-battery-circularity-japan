# Prospective background sensitivity

This analysis compares REMIND SSP2 NPi, PkBudg1000 and PkBudg650 for A0–A5 over 2022–2050. Identifiable Japanese electricity purchases follow JMIP2 in all three pathways. Electricity embedded in aggregate supplier scores follows the supplier pathway.

```bash
python premise_replay.py --inputs PATH_TO_PREPARED_INPUTS --output results/premise.csv
```

The output gives 324 comparisons, each relative to its own BAU total. Climate change uses IPCC 2021 GWP100 excluding biogenic CO₂. The other indicators use ReCiPe 2016 Midpoint (H). See Supplementary Note 5, Tables S21–S22 and Supplementary Data S1.

## Inputs

| File | Required fields or selection |
| --- | --- |
| `indicator_units.csv` | Indicator names in `openlca` |
| `whole_factors.csv` | `path`, `mode`, `component`, `year` and one column per indicator. Selects `mode=regional_absolute`. |
| `quantities_whole.csv` | `year`, `scenario`, `component`, signed `quantity` and `alternative` |
| `jp_compare/electricity_annual.csv` | Annual Japanese factors by indicator. Selects `experiment=Full_fixed_mid` and `electricity=JMIP2`. |
| `reduced_whole.json` | Component `nodes`; keys beginning `power:JPN:JP:` give Japanese electricity by voltage. |
| `carculator/carculator_utils/data/electricity/cumulative_electricity_losses.csv` | Semicolon-delimited loss ratios for `Code=JP` |

The command starts from prepared component factors and quantities. Access to these inputs is subject to the source data licences. The factors use premise 2.5.4 and ecoinvent 3.12 cut-off.

- [Process scores](https://github.com/romainsacchi/carculator_utils/tree/074827e6c63a4a6ad4257c005b4119cb8665f6be/carculator_utils/data/IAM)
- [Regional electricity pathways](https://github.com/Laboratory-for-Energy-Systems-Analysis/premise-hub/tree/11db1e5383f381154fdce36d73cabd022cdd9640/apps/scenario_explorer/data)
- [REMIND regional mapping](https://github.com/polca/premise/blob/dc10cc3725465a214372cfaf673914d64374e60d/premise/iam_variables_mapping/topologies/remind-topology.json)
- [JMIP2 electricity data](https://doi.org/10.5281/zenodo.8383675)
- [premise method](https://doi.org/10.1016/j.rser.2022.112311)
