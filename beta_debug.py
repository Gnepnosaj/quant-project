from pathlib import Path
from src import backtest, indicators, portfolio
from src.run_backtest import load_prices, load_sector_map, load_market_proxy, load_or_compute_betas
px = load_prices(Path('data/prices.parquet'))
px = px.loc['2018-01-01':'2025-01-01'].ffill().dropna(axis=1, how='all')
signal = indicators.momentum_custom(px, lookback_months=12)
sector = load_sector_map(Path('data/sector_map.csv'), px.columns)
weights = portfolio.ranks_to_weights_longshort(signal, top_n=20, bottom_n=20, gross=1.0, cap=0.03, sector_series=sector)
proxy = load_market_proxy(Path('data/market_proxy.parquet'), 'SPY')
betas = load_or_compute_betas(px, proxy, 252, 'SPY').shift(1)
row_date = weights.index[0]
row = weights.loc[row_date]
beta_row = betas.loc[row_date]
from src.backtest import _beta_neutral_row
adj = _beta_neutral_row(row, beta_row, 1.0)
print('row date', row_date)
print('beta before', (row * beta_row).sum())
print('beta after', (adj * beta_row).sum())
print('long sum', row[row>0].sum(), adj[adj>0].sum())
print('short sum', row[row<0].sum(), adj[adj<0].sum())
