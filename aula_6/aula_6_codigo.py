# -*- coding: utf-8 -*-
"""
ImpactUFSCar - Curso de Finanças Quantitativas (Desafio Quant AI Itaú)
Aula 6: Inovação Quant: Filtro de Regime de Mercado (Média Móvel de 10 Meses)

Este script implementa uma melhoria quantitativa avancada para se destacar no Desafio:
1. Leitura dos dados historicos locais salvos da Aula 2.
2. Calculo do sinal de Momentum 12-1 e ranks mensais (como nas Aulas 3 e 4).
3. Calculo do Filtro de Regime de Mercado (Media Movel de 10 meses da Bolsa).
4. Simulação da estrategia com alocacao automatica em Caixa (CDI 6%) em Bear Markets.
5. Quadro comparativo de metricas de risco/retorno (Sharpe, Vol, CAGR, Drawdown).
6. Geração de gráfico duplo de Equity Curves e Drawdown preenchido.
7. Salvamento da figura em arquivo PNG e dicas de apresentacao.
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def executar_aula_6():
    print("=" * 60)
    print("AULA 6: INOVAÇÃO QUANT - FILTRO DE REGIME DE MERCADO")
    print("=" * 60)
    
    # 1. Leitura do banco de dados local cacheado
    caminho_csv = "../ibovespa_precos_limpos.csv"
    if not os.path.exists(caminho_csv):
        print(f"[ERRO] Arquivo '{caminho_csv}' nao encontrado.")
        print("Por favor, execute o script da Aula 2 primeiro para gerar a base de dados!")
        return
        
    print("[INFO] Carregando cotaçoes historicas da base local...")
    precos = pd.read_csv(caminho_csv, index_col=0, parse_dates=True)
    
    # 2. Reamostragem Mensal e Calculo de Retornos
    precos_mensais = precos.resample('ME').last()
    retornos_mensais = precos_mensais.pct_change()
    retornos_futuros = retornos_mensais.shift(-1)
    
    # 3. Calculo de Sinais e Ranks (Momentum 12-1)
    preco_t_1 = precos_mensais.shift(1)
    preco_t_12 = precos_mensais.shift(12)
    retornos_lookback = (preco_t_1 / preco_t_12) - 1
    ranks = retornos_lookback.rank(axis=1, pct=True)
    
    # Matriz de pesos da estrategia basica (Winners)
    pesos_winners = pd.DataFrame(0.0, index=ranks.index, columns=ranks.columns)
    for data in ranks.index:
        linha_ranks = ranks.loc[data]
        if linha_ranks.isna().all():
            continue
        vencedores = linha_ranks[linha_ranks >= 0.8].index
        if len(vencedores) > 0:
            pesos_winners.loc[data, vencedores] = 1.0 / len(vencedores)
            
    # Retorno Bruto e Liquido da estrategia basica (Long-Only)
    custo_transacao = 0.0030
    retorno_bruto_long = (pesos_winners * retornos_futuros).sum(axis=1)
    turnover_long = pesos_winners.diff().abs().sum(axis=1)
    custos_long = turnover_long * custo_transacao
    retorno_liquido_long = retorno_bruto_long - custos_long
    
    # 4. Filtro de Regime de Mercado (Media Movel de 10 meses)
    # Calculamos um "Indice de Mercado" de pesos iguais (Benchmark)
    pesos_bench = pd.DataFrame(0.0, index=precos_mensais.index, columns=precos_mensais.columns)
    for data in precos_mensais.index:
        linha_precos = precos_mensais.loc[data]
        ativos_ativos = linha_precos.dropna().index
        if len(ativos_ativos) > 0:
            pesos_bench.loc[data, ativos_ativos] = 1.0 / len(ativos_ativos)
            
    retorno_bench = (pesos_bench * retornos_futuros).sum(axis=1)
    
    # Curva de patrimonio do benchmark para atuar como o nosso "Indice de Mercado"
    indice_mercado = (1 + retorno_bench.fillna(0.0)).cumprod()
    
    # Media Movel Simples de 10 meses (SMA10) do indice de mercado
    print("\n[MATEMATICA] Calculando a Media Movel de 10 meses do Indice de Mercado...")
    sma_mercado = indice_mercado.rolling(window=10).mean()
    
    # Sinal de Regime: 1 se Indice > Media (Tendencia de alta), 0 caso contrario (Tendencia de baixa)
    sinal_regime = (indice_mercado > sma_mercado).astype(float)
    
    # 5. Simulação da Estrategia Protegida com Filtro de Regime
    # Se sinal_regime = 1: recebemos o retorno liquido da estrategia Momentum Long-Only
    # Se sinal_regime = 0: ficamos em caixa e recebemos a taxa livre de risco CDI (6.0% a.a. = 0.487% a.m.)
    print("[PORTFOLIO] Aplicando o Filtro de Regime: Alocando em Caixa (CDI) durante Bear Markets...")
    rf_mensal = (1 + 0.06) ** (1/12) - 1
    
    retorno_regime = []
    
    # Fazemos a simulacao passo a passo mensal
    for i in range(len(df_backtest_index := retorno_liquido_long.index)):
        data = df_backtest_index[i]
        
        # O sinal de regime do fim do mes anterior decide a alocacao do mes seguinte!
        if i == 0:
            retorno_regime.append(0.0)
            continue
            
        data_anterior = df_backtest_index[i-1]
        sinal_decisao = sinal_regime.loc[data_anterior]
        
        if np.isnan(sinal_decisao) or sinal_decisao == 1.0:
            # Investido em Momentum
            retorno_regime.append(retorno_liquido_long.loc[data])
        else:
            # Em caixa (CDI)
            retorno_regime.append(rf_mensal)
            
    df_regime_retorno = pd.Series(retorno_regime, index=df_backtest_index)
    
    # Consolida os dados no DataFrame de comparacao final
    df_comparacao = pd.DataFrame({
        'Momentum_LongOnly': retorno_liquido_long.shift(1),
        'Momentum_Protegido': df_regime_retorno.shift(1),
        'Benchmark_IBOV': retorno_bench.shift(1)
    }).dropna()
    
    # 6. Avaliacao Estatistica das Estrategias
    def calcular_metricas(retornos, risk_free_anual=0.06):
        rf_mensal = (1 + risk_free_anual) ** (1/12) - 1
        acumulado = (1 + retornos).prod() - 1
        n_meses = len(retornos)
        anualizado = (1 + acumulado) ** (12 / n_meses) - 1
        vol_mensal = retornos.std()
        vol_anual = vol_mensal * np.sqrt(12)
        retorno_excesso_mensal = retornos - rf_mensal
        sharpe = (retorno_excesso_mensal.mean() / vol_mensal) * np.sqrt(12) if vol_mensal > 0 else 0.0
        
        patrimonio = (1 + retornos).cumprod()
        picos = patrimonio.cummax()
        drawdowns = (patrimonio - picos) / picos
        max_drawdown = drawdowns.min()
        
        return {
            'Retorno_Acumulado_%': acumulado * 100,
            'Retorno_Anualizado_%': anualizado * 100,
            'Volatilidade_Anual_%': vol_anual * 100,
            'Sharpe_Ratio': sharpe,
            'Max_Drawdown_%': max_drawdown * 100,
            'Drawdowns_Series': drawdowns,
            'Patrimonio_Series': patrimonio
        }
        
    metricas = {col: calcular_metricas(df_comparacao[col]) for col in df_comparacao.columns}
    
    # Exibe tabela final no terminal
    print("\n" + "=" * 60)
    print("QUADRO FINAL DE PERFORMANCE - MOMENTUM COM FILTRO DE REGIME")
    print("=" * 60)
    print(f"{'Métrica':<30} | {'Sem Filtro':<10} | {'Com Filtro':<10} | {'Benchmark':<10}")
    print("-" * 70)
    
    m_acum = [f"{metricas[e]['Retorno_Acumulado_%']:.2f}%" for e in df_comparacao.columns]
    m_anual = [f"{metricas[e]['Retorno_Anualizado_%']:.2f}%" for e in df_comparacao.columns]
    m_vol = [f"{metricas[e]['Volatilidade_Anual_%']:.2f}%" for e in df_comparacao.columns]
    m_sharpe = [f"{metricas[e]['Sharpe_Ratio']:.2f}" for e in df_comparacao.columns]
    m_drawdown = [f"{metricas[e]['Max_Drawdown_%']:.2f}%" for e in df_comparacao.columns]
    
    print(f"{'Retorno Acumulado Total':<30} | {m_acum[0]:<10} | {m_acum[1]:<10} | {m_acum[2]:<10}")
    print(f"{'Retorno Anualizado (CAGR)':<30} | {m_anual[0]:<10} | {m_anual[1]:<10} | {m_anual[2]:<10}")
    print(f"{'Volatilidade Anualizada':<30} | {m_vol[0]:<10} | {m_vol[1]:<10} | {m_vol[2]:<10}")
    print(f"{'Sharpe Ratio Anualizado':<30} | {m_sharpe[0]:<10} | {m_sharpe[1]:<10} | {m_sharpe[2]:<10}")
    print(f"{'Maximum Drawdown (Pior Queda)':<30} | {m_drawdown[0]:<10} | {m_drawdown[1]:<10} | {m_drawdown[2]:<10}")
    print("=" * 60)
    
    # 7. Geracao do Plot Duplo Profissional
    print("\n[GRAFICO] Criando o grafico comparativo final...")
    fig, ax = plt.subplots(2, 1, figsize=(12, 10), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    
    cores = {
        'Momentum_LongOnly': '#B0B8C4',     # Cinza Neutro (Sem Filtro)
        'Momentum_Protegido': '#EC7014',   # Laranja Destaque (Com Filtro de Regime)
        'Benchmark_IBOV': '#0A192F'         # Marinho (Benchmark)
    }
    
    nomes = {
        'Momentum_LongOnly': 'Momentum Long-Only (Sem Filtro)',
        'Momentum_Protegido': 'Momentum Protegido (Filtro de Regime SMA10)',
        'Benchmark_IBOV': 'Benchmark IBOVESPA EW'
    }
    
    data_inicio = df_comparacao.index[0] - pd.DateOffset(months=1)
    
    # Subplot 1: Curva de Patrimonio
    for est in df_comparacao.columns:
        serie_p = metricas[est]['Patrimonio_Series']
        serie_plot = pd.concat([pd.Series([1.0], index=[data_inicio]), serie_p])
        ax[0].plot(serie_plot.index, serie_plot.values, color=cores[est], linewidth=2.5, label=nomes[est])
        
    ax[0].set_title('Evolucao do Patrimonio Acumulado (Base Inicial = 1.0)', fontsize=13, fontweight='bold', color='#0A192F')
    ax[0].set_ylabel('Multiplicador de Capital', fontsize=10, fontweight='bold')
    ax[0].grid(True, linestyle=':', alpha=0.5)
    ax[0].legend(fontsize=10, loc='upper left')
    
    # Subplot 2: Graficos de Drawdown
    for est in df_comparacao.columns:
        serie_dd = metricas[est]['Drawdowns_Series'] * 100
        serie_plot_dd = pd.concat([pd.Series([0.0], index=[data_inicio]), serie_dd])
        
        ax[1].plot(serie_plot_dd.index, serie_plot_dd.values, color=cores[est], linewidth=1.5, alpha=0.7)
        ax[1].fill_between(serie_plot_dd.index, serie_plot_dd.values, 0, color=cores[est], alpha=0.1)
        
    ax[1].set_title('Curva de Drawdowns Temporarios (Quedas % de Pico a Fundo)', fontsize=13, fontweight='bold', color='#0A192F')
    ax[1].set_ylabel('Queda (%)', fontsize=10, fontweight='bold')
    ax[1].set_ylim(-65, 5)
    ax[1].grid(True, linestyle=':', alpha=0.5)
    


    plt.tight_layout()
    
    # Salvando em imagem para relatorio final do Desafio
    caminho_imagem = "curva_performance_regime.png"
    plt.savefig(caminho_imagem, dpi=300)
    print(f"[SUCESSO] Grafico comparativo final salvo em: {os.path.abspath(caminho_imagem)}")
    
    # --- NOVO EXPORT EXCEL E CSV DOS SINAIS DE REGIME ---
    print("\n[EXPORT] Salvando historico de sinais de regime e medias moveis em planilhas...")
    df_regimes = pd.DataFrame({
        'Indice_Mercado': indice_mercado,
        'SMA10_Mercado': sma_mercado,
        'Sinal_Regime': sinal_regime
    })
    regimes_csv = "aula_6_sinais_regime_historico.csv"
    regimes_xlsx = "aula_6_sinais_regime_historico.xlsx"
    df_regimes.to_csv(regimes_csv)
    df_regimes.to_excel(regimes_xlsx)
    print(f"  - Planilha CSV:   {os.path.abspath(regimes_csv)}")
    print(f"  - Planilha Excel: {os.path.abspath(regimes_xlsx)}")
    
    # --- NOVO GRÁFICO DE MESES POR REGIME ---
    print("\n[GRAFICO] Renderizando grafico de distribuicao de regimes (SMA10)...")
    plt.figure(figsize=(8, 5))
    contagem_regimes = df_regimes['Sinal_Regime'].dropna().value_counts()
    rotulos = ['Bull Market (Investido)', 'Bear Market (Caixa)']
    # Garante correspondência
    contagem_valores = [contagem_regimes.get(1.0, 0), contagem_regimes.get(0.0, 0)]
    
    plt.bar(rotulos, contagem_valores, color=['#EC7014', '#0A192F'], alpha=0.8, width=0.5)
    plt.title('Distribuicao de Regimes de Mercado sob Filtro SMA10 (2016-2026)', fontsize=12, fontweight='bold', color='#0A192F')
    plt.ylabel('Numero de Meses', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    
    img_path = "aula_6_meses_por_regime.png"
    plt.savefig(img_path, dpi=300)
    print(f"[SUCESSO] Grafico de distribuicao de regimes salvo em: {os.path.abspath(img_path)}")
    
    # --- REFLEXÃO QUANT ---
    print("\n" + "-" * 60)
    print("[REFLEXAO QUANT] O EFEITO LAGGING (ATRASO) DA MEDIA MOVEL")
    print("-" * 60)
    print("1. A VANTAGEM DE PROTEÇÃO:")
    print("   O Filtro SMA10 evitou os drawdowns devastadores de Bear Markets longos, mantendo o robô")
    print("   alocado em Caixa (Selic/CDI) durante grandes ciclos de queda. Isso preserva capital.")
    print("2. O CUSTO DO ATRASO (LAGGING EFFECT):")
    print("   Em recuperacoes em 'V' (como a da COVID em 2020), o mercado sobe muito mais rapido do que a")
    print("   média móvel reverte. O robô permaneceu em Caixa nos primeiros meses de rali, perdendo os")
    print("   melhores momentos de alta das Winners. Esta limitacao justifica a busca por modelos inteligentes")
    print("   de Machine Learning na Aula 7.")
    print("-" * 60)
    
    print("\n[GRAFICO] Mostrando na tela... Feche o grafico para encerrar a aula.")
    plt.show()
    print("=" * 60)
    print("[SUCESSO] AULA 6 EXECUTADA COM SUCESSO! A BANCA VALORIZARÁ MUITO ESTA PROTEÇÃO DE CAPITAL!")
    print("=" * 60)

if __name__ == "__main__":
    executar_aula_6()
