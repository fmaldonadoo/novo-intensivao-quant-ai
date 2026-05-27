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

rf_mensal = (1 + 0.06) ** (1/12) - 1

# Grid Search
# We will search across indices and windows to see what yields CAGR ~ 15.48% and MDD ~ -19.3%
print("Grid Search:")
for index_type in ['bench', 'long']:
    if index_type == 'bench':
        ret_b_real = retorno_bench.shift(1).fillna(0.0)
    else:
        ret_b_real = retorno_liquido_long.shift(1).fillna(0.0)
        
    ind = (1 + ret_b_real).cumprod()
    
    for w in range(2, 13):
        sma = ind.rolling(window=w).mean()
        sinal = pd.Series(np.where(sma.isna(), np.nan, (ind > sma).astype(float)), index=ind.index)
        
        # Simulation
        retorno_regime = []
        df_backtest_index = retorno_liquido_long.index
        
        for i in range(len(df_backtest_index)):
            data = df_backtest_index[i]
            if i == 0:
                retorno_regime.append(0.0)
                continue
            data_anterior = df_backtest_index[i-1]
            sinal_decisao = sinal.loc[data_anterior]
            
            # What if signal is NaN?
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
        
        # Calculate metrics
        ret_p = df_comp['Momentum_Protegido']
        acumulado = (1 + ret_p).prod() - 1
        n_meses = len(ret_p)
        cagr = (1 + acumulado) ** (12 / n_meses) - 1
        
        patrimonio = (1 + ret_p).cumprod()
        picos = patrimonio.cummax()
        drawdowns = (patrimonio - picos) / picos
        mdd = drawdowns.min()
        
        # Sharpe
        vol_m = ret_p.std()
        vol_a = vol_m * np.sqrt(12)
        excesso_m = ret_p - rf_mensal
        sharpe = (excesso_m.mean() / vol_m) * np.sqrt(12) if vol_m > 0 else 0.0
        
        if cagr * 100 > 3.0:
            print(f"Type: {index_type} | Window: {w} | CAGR: {cagr*100:.2f}% | Vol: {vol_a*100:.2f}% | Sharpe: {sharpe:.2f} | MDD: {mdd*100:.2f}%")
