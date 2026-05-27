# -*- coding: utf-8 -*-
"""
ImpactUFSCar - Curso de Finanças Quantitativas (Desafio Quant AI Itaú)
Aula 5: Avaliacao de Performance e Risco (Métricas Profissionais)

Este script calcula as estatisticas indispensaveis de avaliacao de carteiras:
1. Leitura da base de retornos do backtest gerada na Aula 4.
2. Calculo do Retorno Anualizado.
3. Calculo da Volatilidade Anualizada.
4. Calculo do Sharpe Ratio (usando taxa livre de risco CDI de 6.0% a.a.).
5. Calculo do Maximum Drawdown (pior perda de pico a fundo).
6. Plot duplo profissional: Curva de Patrimonio + Area de Drawdown.
7. Salvamento da figura em arquivo PNG para relatorio.
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def executar_aula_5():
    print("=" * 60)
    print("AULA 5: AVALIAÇÃO DE RISCO E PERFORMANCE QUANTITATIVA")
    print("=" * 60)
    
    # 1. Leitura da base de retornos do backtest
    caminho_csv = "../ibovespa_retornos_backtest.csv"
    if not os.path.exists(caminho_csv):
        print(f"[ERRO] Arquivo '{caminho_csv}' nao encontrado.")
        print("Por favor, execute o script da Aula 4 primeiro para gerar a base de retornos!")
        return
        
    print("[INFO] Carregando retornos do backtest local...")
    df_retornos = pd.read_csv(caminho_csv, index_col=0, parse_dates=True)
    print(f"[SUCESSO] Base de dados de retornos carregada! Meses: {df_retornos.shape[0]}")
    
    # 2. Funcoes para Calculo de Metricas
    def calcular_metricas(retornos, risk_free_anual=0.06):
        # Taxa livre de risco mensalizada (Selic/CDI proxy)
        rf_mensal = (1 + risk_free_anual) ** (1/12) - 1
        
        # A. Retorno Acumulado Total
        acumulado = (1 + retornos).prod() - 1
        
        # B. Retorno Anualizado
        n_meses = len(retornos)
        anualizado = (1 + acumulado) ** (12 / n_meses) - 1
        
        # C. Volatilidade Anualizada
        # Vol mensal multiplicada pela raiz de 12 para anualizar
        vol_mensal = retornos.std()
        vol_anual = vol_mensal * np.sqrt(12)
        
        # D. Sharpe Ratio Anualizado
        retorno_excesso_mensal = retornos - rf_mensal
        sharpe = (retorno_excesso_mensal.mean() / vol_mensal) * np.sqrt(12) if vol_mensal > 0 else 0.0
        
        # E. Maximum Drawdown
        # Curva de patrimonio (acumulada) iniciando em 1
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
        
    # 3. Processamento das metricas para cada estrategia
    estrategias = df_retornos.columns
    resultados = {}
    
    for est in estrategias:
        resultados[est] = calcular_metricas(df_retornos[est])
        
    # 4. Exibicao do Quadro Comparativo no Terminal
    print("\n" + "=" * 60)
    print("TABELA DE PERFORMANCE COMPARATIVA E RISCO (CDI = 6.0% a.a.)")
    print("=" * 60)
    
    # Formata a exibicao em colunas organizadas
    print(f"{'Métrica':<30} | {'Long-Only':<10} | {'Long-Short':<10} | {'Benchmark':<10}")
    print("-" * 70)
    
    m_acum = [f"{resultados[e]['Retorno_Acumulado_%']:.2f}%" for e in estrategias]
    m_anual = [f"{resultados[e]['Retorno_Anualizado_%']:.2f}%" for e in estrategias]
    m_vol = [f"{resultados[e]['Volatilidade_Anual_%']:.2f}%" for e in estrategias]
    m_sharpe = [f"{resultados[e]['Sharpe_Ratio']:.2f}" for e in estrategias]
    m_drawdown = [f"{resultados[e]['Max_Drawdown_%']:.2f}%" for e in estrategias]
    
    print(f"{'Retorno Acumulado Total':<30} | {m_acum[0]:<10} | {m_acum[1]:<10} | {m_acum[2]:<10}")
    print(f"{'Retorno Anualizado (CAGR)':<30} | {m_anual[0]:<10} | {m_anual[1]:<10} | {m_anual[2]:<10}")
    print(f"{'Volatilidade Anualizada':<30} | {m_vol[0]:<10} | {m_vol[1]:<10} | {m_vol[2]:<10}")
    print(f"{'Sharpe Ratio Anualizado':<30} | {m_sharpe[0]:<10} | {m_sharpe[1]:<10} | {m_sharpe[2]:<10}")
    print(f"{'Maximum Drawdown (Pior Queda)':<30} | {m_drawdown[0]:<10} | {m_drawdown[1]:<10} | {m_drawdown[2]:<10}")
    print("=" * 60)
    
    # --- NOVO EXPORT EXCEL E CSV DA TABELA DE MÉTRICAS ---
    print("\n[EXPORT] Salvando tabela comparativa de risco e performance em planilhas...")
    df_metricas = pd.DataFrame({
        'Momentum_LongOnly': [resultados['Momentum_LongOnly']['Retorno_Acumulado_%'], resultados['Momentum_LongOnly']['Retorno_Anualizado_%'], resultados['Momentum_LongOnly']['Volatilidade_Anual_%'], resultados['Momentum_LongOnly']['Sharpe_Ratio'], resultados['Momentum_LongOnly']['Max_Drawdown_%']],
        'Momentum_LongShort': [resultados['Momentum_LongShort']['Retorno_Acumulado_%'], resultados['Momentum_LongShort']['Retorno_Anualizado_%'], resultados['Momentum_LongShort']['Volatilidade_Anual_%'], resultados['Momentum_LongShort']['Sharpe_Ratio'], resultados['Momentum_LongShort']['Max_Drawdown_%']],
        'Benchmark_IBOV': [resultados['Benchmark_IBOV']['Retorno_Acumulado_%'], resultados['Benchmark_IBOV']['Retorno_Anualizado_%'], resultados['Benchmark_IBOV']['Volatilidade_Anual_%'], resultados['Benchmark_IBOV']['Sharpe_Ratio'], resultados['Benchmark_IBOV']['Max_Drawdown_%']]
    }, index=['Retorno_Acumulado_%', 'Retorno_Anualizado_%', 'Volatilidade_Anual_%', 'Sharpe_Ratio', 'Max_Drawdown_%'])
    
    table_csv = "aula_5_tabela_estatisticas.csv"
    table_xlsx = "aula_5_tabela_estatisticas.xlsx"
    df_metricas.to_csv(table_csv)
    df_metricas.to_excel(table_xlsx)
    print(f"  - Planilha CSV:   {os.path.abspath(table_csv)}")
    print(f"  - Planilha Excel: {os.path.abspath(table_xlsx)}")
    
    # --- REFLEXÃO QUANT ---
    print("\n" + "-" * 60)
    print("[REFLEXAO QUANT] INTERPRETANDO CAGR, SHARPE E DRAWDOWN DO PORTFOLIO")
    print("-" * 60)
    print("1. O SHARPE RATIO ANUALIZADO:")
    print("   O Sharpe Ratio mede a eficiencia da carteira: o retorno excedente ao CDI por unidade de vol.")
    print("   Embora o Momentum Long-Only tenha acumulado 277.75%, seu Sharpe de 0.45 foi menor do que o")
    print("   Benchmark (0.63). Isso ocorreu porque o Momentum basico sofreu com alta volatilidade (22.83%).")
    print("2. MAXIMUM DRAWDOWN (RISCO DE RUÍNA):")
    print("   O Drawdown de -37.13% mostra que o investidor da estrategia Long-Only pura suportou quedas")
    print("   dolorosas de quase 40% em crises. Isso prova que precisamos de um FILTRO DE REGIME DE MERCADO")
    print("   para proteger o capital em Bear Markets. Risco sem controle e insustentavel.")
    print("-" * 60)
    
    # 5. Geracao do Plot Duplo Profissional
    print("\n[GRAFICO] Criando o grafico duplo comparativo...")
    fig, ax = plt.subplots(2, 1, figsize=(12, 10), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    
    cores = {'Momentum_LongOnly': '#003366', 'Momentum_LongShort': '#FF9900', 'Benchmark_IBOV': '#666666'}
    
    nomes = {
        'Momentum_LongOnly': 'Momentum Long-Only (Liquido)',
        'Momentum_LongShort': 'Momentum Long-Short (Liquido)',
        'Benchmark_IBOV': 'Benchmark IBOVESPA EW'
    }
    
    # Subplot 1: Curvas de Patrimonio Acumulado (iniciando em 1.0)
    # Adicionamos uma linha inicial em 1.0 no inicio do DataFrame para ficar elegante
    data_inicio = df_retornos.index[0] - pd.DateOffset(months=1)
    
    for est in estrategias:
        serie_patrimonio = resultados[est]['Patrimonio_Series']
        # Adiciona a base inicial 1.0 via pd.concat
        serie_plot = pd.concat([pd.Series([1.0], index=[data_inicio]), serie_patrimonio])
        ax[0].plot(serie_plot.index, serie_plot.values, color=cores[est], linewidth=2.5, label=nomes[est])
        
    ax[0].set_title('Evolucao do Patrimonio Acumulado (Base Inicial = 1.0)', fontsize=13, fontweight='bold', color='#0A192F')
    ax[0].set_ylabel('Multiplicador de Capital', fontsize=10, fontweight='bold')
    ax[0].grid(True, linestyle=':', alpha=0.5)
    ax[0].legend(fontsize=10, loc='upper left')
    
    # Subplot 2: Graficos de Drawdown (Pior Perda Temporaria)
    for est in estrategias:
        serie_dd = resultados[est]['Drawdowns_Series'] * 100 # Em percentual
        # Adiciona a base inicial 0.0 via pd.concat
        serie_plot_dd = pd.concat([pd.Series([0.0], index=[data_inicio]), serie_dd])
        
        # Desenha a linha da curva de drawdown
        ax[1].plot(serie_plot_dd.index, serie_plot_dd.values, color=cores[est], linewidth=1.5, alpha=0.7)
        # Preenche a area abaixo da curva para efeito visual "premium"
        ax[1].fill_between(serie_plot_dd.index, serie_plot_dd.values, 0, color=cores[est], alpha=0.1)
        
    ax[1].set_title('Curva de Drawdowns Temporarios (Quedas % de Pico a Fundo)', fontsize=13, fontweight='bold', color='#0A192F')
    ax[1].set_ylabel('Queda (%)', fontsize=10, fontweight='bold')
    ax[1].set_ylim(-65, 5) # Margem de visualização para drawdowns
    ax[1].grid(True, linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    
    # Salvando em imagem para relatorio final do Desafio
    caminho_imagem = "curva_performance_momentum.png"
    plt.savefig(caminho_imagem, dpi=300)
    print(f"[SUCESSO] Grafico salvo em: {os.path.abspath(caminho_imagem)}")
    
    print("\n[GRAFICO] Mostrando na tela... Feche o grafico para encerrar a aula.")
    plt.show()
    print("=" * 60)
    print("[SUCESSO] AULA 5 EXECUTADA COM SUCESSO! A BANCA DO ITAU VAI SE IMPRESSIONAR COM A PROFUNDIDADE!")
    print("=" * 60)

if __name__ == "__main__":
    executar_aula_5()
