from pathlib import Path
from src import indicators, portfolio
from src.run_backtest import load_prices, load_sector_map, load_market_proxy, load_or_compute_betas
from src.backtest import _beta_neutral_row
px=load_prices(Path('data/prices.parquet'))
px=px.loc['2018-01-01':'2025-01-01'].ffill().dropna(axis=1,how='all')
signal=indicators.momentum_custom(px,lookback_months=12)
sector=load_sector_map(Path('data/sector_map.csv'),px.columns)
weights=portfolio.ranks_to_weights_longshort(signal,top_n=20,bottom_n=20,gross=1.0,cap=0.03,sector_series=sector)
proxy=load_market_proxy(Path('data/market_proxy.parquet'),'SPY')
betas=load_or_compute_betas(px,proxy,252,'SPY').shift(1)
row_date=weights.index[0]
row=weights.loc[row_date]
beta_row=betas.loc[row_date]
long_mask=row>0
short_mask=row<0
beta_valid=beta_row.notna()
long_valid=long_mask & beta_valid
short_valid=short_mask & beta_valid
print('B_L weights sum', row[long_valid].sum())
print('B_S weights abs sum', row[short_valid].abs().sum())
print('B_L mean', (row[long_valid]*beta_row[long_valid]).sum()/row[long_valid].sum())
print('B_S mean', (row[short_valid].abs()*beta_row[short_valid]).sum()/row[short_valid].abs().sum())
