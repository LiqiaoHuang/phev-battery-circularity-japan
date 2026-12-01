"""Calculate the premise sensitivity with Japanese electricity fixed to JMIP2."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PATHWAYS = ('NPi', 'PkBudg1000', 'PkBudg650')
ALTERNATIVES = ('A0', 'A1', 'A2', 'A3', 'A4', 'A5')
YEARS = pd.Index(range(2022, 2051), name='year')
JAPANESE_ELECTRICITY = (
    'Electricity_Japan_BESS_operation',
    'Electricity_Japan_PHEV_service',
    'Electricity_Japan_LFP_stationary',
)


def replay(inputs):
    """Replace identifiable Japanese electricity and sum annual component impacts."""
    categories = pd.read_csv(inputs / 'indicator_units.csv').openlca.tolist()
    if len(set(categories)) != 18 or len(categories) != 18 or pd.isna(categories).any():
        raise ValueError('Expected 18 distinct indicator names in indicator_units.csv.')

    factors = pd.read_csv(inputs / 'whole_factors.csv').query("mode == 'regional_absolute'")
    quantities = pd.read_csv(inputs / 'quantities_whole.csv')
    grid = pd.read_csv(inputs / 'jp_compare/electricity_annual.csv')
    jmip = grid.query("experiment == 'Full_fixed_mid' and electricity == 'JMIP2'")
    jmip = jmip.set_index('year')[categories].sort_index()
    if not jmip.index.equals(YEARS) or not np.isfinite(jmip.to_numpy()).all():
        raise ValueError('JMIP2 inputs must contain a finite factor for each year and indicator.')

    losses = pd.read_csv(
        inputs / 'carculator/carculator_utils/data/electricity/cumulative_electricity_losses.csv',
        sep=';',
    ).set_index('Code').loc['JP']
    if not np.isfinite(losses[['HV', 'MV', 'LV']].astype(float)).all() or losses.LV <= 0:
        raise ValueError('Invalid Japanese voltage-level grid loss factors.')
    nodes = json.loads((inputs / 'reduced_whole.json').read_text())
    component_kwh = pd.Series({
        component: sum(
            quantity * losses[key.split(':')[-1]] / losses.LV
            for key, (quantity, _) in record['nodes'].items()
            if key.startswith('power:JPN:JP:')
        )
        for component, record in nodes.items()
    })

    if not np.isfinite(quantities.quantity).all() or not np.isfinite(factors[categories]).all().all():
        raise ValueError('Activity quantities and component factors must be finite.')
    if set(quantities.year) != set(YEARS) or set(quantities.alternative) != set(ALTERNATIVES):
        raise ValueError('Expected activities for 2022–2050 and A0–A5.')
    if set(quantities.scenario) != {'BAU', 'Circular'} or set(factors.path) != set(PATHWAYS):
        raise ValueError('Expected both scenarios and the three REMIND SSP2 pathways.')

    summaries = []
    for pathway in PATHWAYS:
        by_component = (
            factors.loc[factors.path.eq(pathway)].set_index(['year', 'component'])[categories].sort_index()
        )
        years = by_component.index.get_level_values('year')
        kwh = component_kwh.reindex(by_component.index.get_level_values('component'))
        if by_component.index.has_duplicates or set(years) != set(YEARS) or not np.isfinite(kwh).all():
            raise ValueError(f'Invalid year-component keys or Japanese electricity volumes for {pathway}.')

        remind_grid = by_component.xs(JAPANESE_ELECTRICITY[0], level='component').reindex(YEARS)
        grid_delta = (jmip - remind_grid).reindex(years)
        adjusted = by_component + grid_delta.to_numpy() * kwh.to_numpy()[:, None]
        for component in JAPANESE_ELECTRICITY:
            if not np.allclose(adjusted.xs(component, level='component'), jmip, rtol=1e-9, atol=1e-14):
                raise ValueError(f'Japanese electricity does not reproduce JMIP2 for {pathway}/{component}.')

        annual = quantities.merge(
            adjusted.reset_index(), on=['year', 'component'], how='left', validate='many_to_one',
        )
        if annual[categories].isna().any().any():
            raise ValueError(f'Missing year-component factors for {pathway}.')
        annual[categories] = annual[categories].mul(annual.quantity, axis=0)
        totals = annual.groupby(['alternative', 'scenario'])[categories].sum()
        totals = totals.stack().rename('impact').rename_axis(index=['alternative', 'scenario', 'indicator'])
        totals = totals.unstack('scenario').reindex(columns=['BAU', 'Circular'])
        if len(totals) != len(ALTERNATIVES) * len(categories) or totals.isna().any().any():
            raise ValueError(f'Incomplete pathway totals for {pathway}.')
        if not totals.BAU.gt(0).all():
            raise ValueError(f'All pathway comparisons require a positive BAU denominator for {pathway}.')
        totals['delta'] = totals.Circular - totals.BAU
        totals['change_pct'] = 100 * (totals.Circular / totals.BAU - 1)
        summaries.append(totals.reset_index().assign(path=pathway))

    return pd.concat(summaries, ignore_index=True)[
        ['alternative', 'path', 'indicator', 'BAU', 'Circular', 'delta', 'change_pct']
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True, help='Directory of prepared factors and activities.')
    parser.add_argument('--output', type=Path, required=True, help='Output CSV.')
    args = parser.parse_args()
    results = replay(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f'Wrote {len(results)} comparisons to {args.output}')


if __name__ == '__main__':
    main()
