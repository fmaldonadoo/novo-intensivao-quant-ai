# -*- coding: utf-8 -*-
"""
ImpactUFSCar - Curso de Finanças Quantitativas (Desafio Quant AI Itaú)
Aula 4: O Motor de Backtest Vetorizado (Simulação Histórica)

Este script implementa o motor de simulação (backtest) vetorizado:
1. Leitura dos dados historicos locais da Aula 2.
2. Reamostragem mensal de precos e calculo de retornos mensais.
3. Calculo dos Sinais e Ranks Cross-Seccionais (assim como na Aula 3).
4. Calculo dos retornos futuros (.shift(-1)) para evitar Lookahead Bias!
5. Modelagem de custos de transacao realistas baseado em turnover (giro).
6. Simulação histórica das estrategias Long-Only, Long-Short e Benchmark.
7. Salvamento local dos retornos das carteiras em CSV para a Aula 5.
"""

import sys
import os
import pandas as pd
import numpy as np

def executar_aula_4():
    print("=" * 60)
    print("AULA 4: SIMULAÇÃO HISTÓRICA (BACKTEST) VETORIZADA")
    print("=" * 60)
    
    # 1. Leitura do banco de dados local cacheado
    caminho_csv = "../ibovespa_precos_limpos.csv"
    if not os.path.exists(caminho_csv):
        print(f"[ERRO] Arquivo '{caminho_csv}' nao encontrado.")
        print("Por favor, execute o script da Aula 2 primeiro para gerar a base de dados!")
        return
        
    print("[INFO] Carregando cotaçoes historicas da base local...")
    precos = pd.read_csv(caminho_csv, index_col=0, parse_dates=True)
    
    # 2. Reamostragem Mensal e Calculo de Retornos Mensais
    precos_mensais = precos.resample('ME').last()
    retornos_mensais = precos_mensais.pct_change()
    
    # 3. Lógica Critica: Retornos Futuros (shift(-1))
    # EXTREMAMENTE IMPORTANTE: A carteira definida no fim do mes t gerará retornos
    # ao longo do mes t+1. Multiplicar os pesos do mes t pelos retornos do mes t 
    # causaria Lookahead Bias (usar informacao futura).
    # Por isso, alinhamos os pesos do mes t com os retornos do mes t+1 deslocando
    # os retornos mensais para tras via shift(-1).
    print("\n[RIGOR] Alinhando pesos atuais com retornos futuros para evitar Lookahead Bias...")
    retornos_futuros = retornos_mensais.shift(-1)
    
    # 4. Calculo dos Sinais de Momentum 12-1 e Ranks
    preco_t_1 = precos_mensais.shift(1)
    preco_t_12 = precos_mensais.shift(12)
    retornos_lookback = (preco_t_1 / preco_t_12) - 1
    
    print("[MATEMATICA] Ranquando ativos cross-seccionalmente...")
    ranks = retornos_lookback.rank(axis=1, pct=True)
    
    # 5. Criacao das Matrizes de Pesos (Winners vs. Losers)
    pesos_winners = pd.DataFrame(0.0, index=ranks.index, columns=ranks.columns)
    pesos_losers = pd.DataFrame(0.0, index=ranks.index, columns=ranks.columns)
    
    for data in ranks.index:
        linha_ranks = ranks.loc[data]
        if linha_ranks.isna().all():
            continue
            
        vencedores = linha_ranks[linha_ranks >= 0.8].index
        perdedores = linha_ranks[linha_ranks <= 0.2].index
        
        if len(vencedores) > 0:
            pesos_winners.loc[data, vencedores] = 1.0 / len(vencedores)
        if len(perdedores) > 0:
            pesos_losers.loc[data, perdedores] = 1.0 / len(perdedores)
            
    # 6. Simulação e Dedução de Custos de Transação (Turnover)
    # A banca da Itau Asset exige realismo! Operar na bolsa custa dinheiro: 
    # corretagem, emolumentos B3 e slippage (impacto de mercado).
    # Assumimos custo transacional c = 0.30% (30 bps) por cada 100% de giro de carteira.
    custo_transacao = 0.0030
    
    print("\n[ENGENHARIA] Calculando o Giro de Carteira (Turnover) e deduzindo custos reais...")
    
    # A. Estrategia Long-Only (Apenas Comprar Winners)
    # Retorno Bruto: soma ponderada dos pesos pelos retornos futuros de cada ativo
    retorno_bruto_long = (pesos_winners * retornos_futuros).sum(axis=1)
    
    # Turnover (Giro): diferenca absoluta dos pesos entre o mes atual e o mes anterior
    turnover_long = pesos_winners.diff().abs().sum(axis=1)
    custos_long = turnover_long * custo_transacao
    retorno_liquido_long = retorno_bruto_long - custos_long
    
    # B. Estrategia Long-Short (Comprar Winners e Vender Losers)
    # Carteira Long-Short tem pesos de compra (winners) e pesos de venda (-losers)
    pesos_long_short = pesos_winners - pesos_losers
    retorno_bruto_ls = (pesos_long_short * retornos_futuros).sum(axis=1)
    
    turnover_ls = pesos_long_short.diff().abs().sum(axis=1)
    custos_ls = turnover_ls * custo_transacao
    retorno_liquido_ls = retorno_bruto_ls - custos_ls
    
    # C. Carteira Benchmark (Pesos Iguais em todos os ativos do IBOVESPA disponiveis)
    # Representa a performance media de mercado de pesos iguais
    pesos_bench = pd.DataFrame(0.0, index=precos_mensais.index, columns=precos_mensais.columns)
    for data in precos_mensais.index:
        linha_precos = precos_mensais.loc[data]
        ativos_ativos = linha_precos.dropna().index
        if len(ativos_ativos) > 0:
            pesos_bench.loc[data, ativos_ativos] = 1.0 / len(ativos_ativos)
            
    retorno_bench = (pesos_bench * retornos_futuros).sum(axis=1)
    
    # Consolida os retornos no DataFrame final
    # Deslocamos os retornos 1 periodo para frente para que fiquem alinhados com a data do retorno efetivo
    df_backtest = pd.DataFrame({
        'Momentum_LongOnly': retorno_liquido_long.shift(1),
        'Momentum_LongShort': retorno_liquido_ls.shift(1),
        'Benchmark_IBOV': retorno_bench.shift(1)
    }).dropna()
    


    # 7. Salvamento dos Dados de Retornos
    caminho_saida = "../ibovespa_retornos_backtest.csv"
    df_backtest.to_csv(caminho_saida)
    
    print("\n[SALVAMENTO] RESULTADOS DA SIMULAÇÃO SALVOS:")
    print(f"  - Arquivo de Retornos: {os.path.abspath(caminho_saida)}")
    print(f"  - Total de meses simulados: {df_backtest.shape[0]}")
    
    # 8. Visualizacao Rapida da Performance Acumulada
    # Retorno acumulado = Produto de (1 + retorno) - 1
    acumulado_long = (1 + df_backtest['Momentum_LongOnly']).prod() - 1
    acumulado_ls = (1 + df_backtest['Momentum_LongShort']).prod() - 1
    acumulado_bench = (1 + df_backtest['Benchmark_IBOV']).prod() - 1
    
    # --- NOVO EXPORT EXCEL E CSV DA CURVA DE PATRIMÔNIO ---
    print("\n[EXPORT] Salvando curvas de patrimonio acumulado em planilhas...")
    df_equity = (1 + df_backtest).cumprod()
    equity_csv = "aula_4_performance_acumulada.csv"
    equity_xlsx = "aula_4_performance_acumulada.xlsx"
    df_equity.to_csv(equity_csv)
    df_equity.to_excel(equity_xlsx)
    print(f"  - Planilha CSV:   {os.path.abspath(equity_csv)}")
    print(f"  - Planilha Excel: {os.path.abspath(equity_xlsx)}")
    
    # --- NOVO GRÁFICO DE TURNOVER E FRICÇÕES ---
    print("\n[GRAFICO] Renderizando grafico comparativo de Turnover e Custos...")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 5))
    
    avg_turnover_long = turnover_long.mean() * 100
    avg_turnover_ls = turnover_ls.mean() * 100
    
    tot_custo_long = custos_long.sum() * 100
    tot_custo_ls = custos_ls.sum() * 100
    
    bar_width = 0.35
    labels = ['Turnover Mensal Medio (%)', 'Custos Transacionais Totais (%)']
    long_values = [avg_turnover_long, tot_custo_long]
    ls_values = [avg_turnover_ls, tot_custo_ls]
    
    x = np.arange(len(labels))
    plt.bar(x - bar_width/2, long_values, bar_width, label='Momentum Long-Only', color='#EC7014')
    plt.bar(x + bar_width/2, ls_values, bar_width, label='Momentum Long-Short', color='#0A192F')
    
    plt.title('Giro (Turnover) e Impacto dos Custos de Transacao da B3 (2016-2026)', fontsize=12, fontweight='bold', color='#0A192F')
    plt.xticks(x, labels)
    plt.ylabel('Percentual (%)', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    
    img_path = "aula_4_turnover_friccoes.png"
    plt.savefig(img_path, dpi=300)
    print(f"[SUCESSO] Grafico de Turnover salvo em: {os.path.abspath(img_path)}")
    
    # --- REFLEXÃO QUANT ---
    print("\n" + "-" * 60)
    print("[REFLEXAO QUANT] POR QUE A CARTEIRA LONG-SHORT DESEMPENHOU PIOR?")
    print("-" * 60)
    print("1. CUSTOS DE TRANSAÇÃO EM DOBRO:")
    print(f"   A carteira Long-Short gira muito mais, apresentando Turnover mensal medio de {avg_turnover_ls/100:.2%}")
    print(f"   gerando um custo acumulado total de {tot_custo_ls/100:.2%} contra {tot_custo_long/100:.2%} da Long-Only.")
    print("   No mercado real, o atrito transacional corroe lucros teoricos rapidamente.")
    print("2. O RISCO DE SHORT SQUEEZE E ALUGUEL NA B3:")
    print("   A perna vendida (Losers) sofre com custos de aluguel de acoes estruturalmente caros")
    print("   no Brasil e riscos de reversao violenta em ralis da bolsa, gerando drawdowns assimetricos.")
    print("-" * 60)
    
    print("\n" + "=" * 60)
    print("[RETORNOS] RETORNOS HISTÓRICOS ACUMULADOS DA SIMULAÇÃO (2016-2026):")
    print("=" * 60)
    print(f"  - Momentum Long-Only (Liquido):  {acumulado_long * 100:.2f}%")
    print(f"  - Momentum Long-Short (Liquido): {acumulado_ls * 100:.2f}%")
    print(f"  - Benchmark IBOVESPA EW:         {acumulado_bench * 100:.2f}%")
    print("=" * 60)
    print("[SUCESSO] Backtest vetorizado concluido! Tudo pronto para a analise de risco na Aula 5.")
    print("=" * 60)

if __name__ == "__main__":
    executar_aula_4()
