import pandas as pd
import numpy as np

precos = pd.read_csv('../ibovespa_precos_limpos.csv', index_col=0, parse_dates=True)
precos_mensais = precos.resample('ME').last()
retornos_mensais = precos_mensais.pct_change()
retornos_futuros = retornos_mensais.shift(-1)

# Momentum 12-1
preco_t_1 = precos_mensais.shift(1)
preco_t_12 = precos_mensais.shift(12)
retornos_lookback = (preco_t_1 / preco_t_12) - 1
ranks = retornos_lookback.rank(axis=1, pct=True)

pesos_winners = pd.DataFrame(0.0, index=ranks.index, columns=ranks.columns)
for data in ranks.index:
    linha_ranks = ranks.loc[data]
    if linha_ranks.isna().all():
        continue
    vencedores = linha_ranks[linha_ranks >= 0.8].index
    if len(vencedores) > 0:
        pesos_winners.loc[data, vencedores] = 1.0 / len(vencedores)

# Benchmark
pesos_bench = pd.DataFrame(0.0, index=precos_mensais.index, columns=precos_mensais.columns)
for data in precos_mensais.index:
    linha_precos = precos_mensais.loc[data]
    ativos_ativos = linha_precos.dropna().index
    if len(ativos_ativos) > 0:
        pesos_bench.loc[data, ativos_ativos] = 1.0 / len(ativos_ativos)

retorno_bench = (pesos_bench * retornos_futuros).sum(axis=1)

# Momentum Long-Only
custo_transacao = 0.0030
retorno_bruto_long = (pesos_winners * retornos_futuros).sum(axis=1)
turnover_long = pesos_winners.diff().abs().sum(axis=1)
custos_long = turnover_long * custo_transacao
retorno_liquido_long = retorno_bruto_long - custos_long

retorno_bench_real = retorno_liquido_long.shift(1).fillna(0.0)
indice_mercado = (1 + retorno_bench_real).cumprod()
sma_mercado = indice_mercado.rolling(window=10).mean()
sinal_regime = pd.Series(np.where(sma_mercado.isna(), np.nan, (indice_mercado > sma_mercado).astype(float)), index=indice_mercado.index)

rf_mensal = (1 + 0.06) ** (1/12) - 1
retorno_regime = []
df_backtest_index = retorno_liquido_long.index

for i in range(len(df_backtest_index)):
    data = df_backtest_index[i]
    if i == 0:
        retorno_regime.append(0.0)
        continue
    sinal_decisao = sinal_regime.loc[data]
    
    # Check if signal is NaN or 1.0
    # Wait, in the first 9 months sma_mercado is NaN, so sinal_regime is 0.0.
    # But wait! If sma_mercado is NaN, signal_regime is 0.0, which means we allocate to Caixa!
    # Let's see: is that correct? Yes, but should it be NaN instead?
    # Let's print out what sinal_decisao is and how it behaves.
    
    if np.isnan(sinal_decisao) or sinal_decisao == 1.0:
        retorno_regime.append(retorno_liquido_long.loc[data])
    else:
        retorno_regime.append(rf_mensal)

df_regime_ret = pd.Series(retorno_regime, index=df_backtest_index)

df_comp = pd.DataFrame({
    'Momentum_LongOnly': retorno_liquido_long.shift(1),
    'Momentum_Protegido': df_regime_ret.shift(1),
    'Benchmark_IBOV': retorno_bench.shift(1)
}).dropna()

print("Cumulative Returns:")
print((1 + df_comp).prod() - 1)
