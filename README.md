# PHEV battery circularity in Japan

This model compares business as usual (BAU) with a domestic circular strategy for plug-in hybrid electric vehicle batteries in Japan from 2022 to 2050. It tracks vehicle service, second-life storage and material recovery, then calculates environmental impacts and social risk from the resulting activities.

## Fleet model

Use Python 3.10 or later. The tested NumPy and pandas versions are in `requirements-tested.txt`.

```bash
python -m pip install -r requirements.txt
python run_model.py --case all
python validate_model.py --flows results
```

The commands run the base case and six intervention settings, save annual flows and activities to `results/`, and check mobility and storage balances. Omit `--case all` to run the base case alone. `material_balance.csv` tracks the original fleet. `run_metadata.json` records parameters and input hashes.

BAU allocates each manufactured cohort to export (18%), domestic black mass preparation (25%) and domestic disposal (57%). The export shares of the full cohort are 10% for New Zealand, 4% for Mongolia, 3% for Australia and 1% for Kenya. Modelled recovery yields are 24.5 kg NiSO₄, 3.10 kg CoSO₄ and 7.4 kg Li₂CO₃ per pack (Supplementary Note 1 and Tables S1–S2). Table S3 lists the inputs and outputs per pack or module. Table S4 reports cumulative fleet activities for the main comparison (A0).

### Replacement mobility

The default activity tables use existing used vehicles (A0). To calculate another case in Supplementary Table S10, generate a separate set of activity tables and pass its directory to the impact command with `--flows`.

```bash
python activities.py --flows results --alternative A4 --output results/A4
```

A1 uses new NMC811 batteries, A2 uses new LFP modules, A3 splits existing vehicles and new NMC811 batteries equally, A4 splits new NMC811 batteries and LFP modules equally, and A5 leaves the displaced mobility unmet. The LFP share in A2 and A4 uses equivalent capacity and a Japanese disposal proxy. It removes the corresponding Australian black mass processing, Korean recovery and salt credits assigned in A0.

## Impact calculations

Supply characterised factors with columns `factor_key,activity_unit,indicator,factor`. For environmental factors, use the `component` and `environmental_unit` fields from `data/activity_mapping.csv`. For social factors, use `social_factor_key` and `social_unit`. Each nonzero activity requires all indicators in the corresponding indicator CSV under `data/`.

The main analysis credits avoided primary salt production and excludes a separate primary make-up charge for lost overseas recovery (Supplementary Table S11). Factor values are per reference unit before applying activity multipliers or credit signs. Environmental factors use ReCiPe 2016 Midpoint (H) without long-term emissions. Social factors use medium risk hours (mrh) and include the fuel-trade adjustment in Supplementary Note 4.

```bash
python impact_calculation.py --assessment social --factors PATH_TO_SOCIAL_FACTORS.csv
```

The command reports component totals, changes by indicator and the sum over 91 retained indicators. For country contributions, supply factors by `upstream_country`; the output includes `upstream_countries.csv`.

### Electricity pathways

Download the AR6 v1.1 ISO3 and R10 CSVs from the [AR6 Scenario Explorer](https://data.ece.iiasa.ac.at/ar6/) and the Japanese pathways from [JMIP2](https://doi.org/10.5281/zenodo.8383675). Supplementary Note 3 and Table S6 list the selected pathways.

```bash
python electricity.py --source-dir PATH_TO_AR6_DIRECTORY \
  --japan-source PATH_TO_JMIP2.csv \
  --japan-technology-factors PATH_TO_JAPAN_TECHNOLOGY_FACTORS.csv

python impact_calculation.py --assessment environment \
  --factors PATH_TO_ENVIRONMENT_FACTORS.csv \
  --grid-shares results/annual_electricity_shares.csv \
  --technology-factors PATH_TO_FOREIGN_TECHNOLOGY_FACTORS.csv \
  --japan-model-factors results/japan_model_factors.csv \
  --embedded-grid-multipliers PATH_TO_EMBEDDED_GRID_MULTIPLIERS.csv
```

Technology factors use `technology,indicator,factor_per_kwh`. Add the ISO3 `country` column for foreign factors and match technology names to the generated shares. Japan uses annual absolute factors. Elsewhere, the generation index scales 2022 electricity factors. The embedded-grid CSV uses `component,indicator,multiplier` for each indicator and grid-linked wet-refining route. The multiplier is the share of the route factor attributable to embedded electricity divided by its mapped grid share in `data/activity_mapping.csv`. Use the multipliers paired with the supplied route factors. Omit the grid inputs for a static calculation.

### Prospective background sensitivity

[`premise_replay.py`](docs/premise.md) calculates the three REMIND SSP2 pathways with identifiable Japanese electricity purchases fixed to JMIP2. Results are reported in Supplementary Note 5, Tables S21–S22 and Supplementary Data S1.

## Data and licence

The fleet model runs with the inputs in this repository. The impact calculations and prospective sensitivity start from separately supplied study factors and prepared inputs. Use inputs that your data licences permit. Access to [ecoinvent](https://ecoinvent.org/) and [PSILCA](https://psilca.net/) is subject to their licences. The code is available under the [MIT License](LICENSE).
