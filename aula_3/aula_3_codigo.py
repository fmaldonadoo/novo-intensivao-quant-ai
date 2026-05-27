# -*- coding: utf-8 -*-
"""
ImpactUFSCar - Curso de Finanças Quantitativas (Desafio Quant AI Itaú)
Aula 3: A Tese de Momentum & Ranks Cross-Seccionais (Código Prático)

Este script demonstra como construir os sinais de investimento de forma vetorizada:
1. Leitura dos dados historicos locais salvos da Aula 2.
2. Reamostragem dos dados diarios para frequencia mensal (standard de rebalanceamento).
3. Calculo do sinal clássico de Momentum 12-1 (Janela de 12 meses sem o ultimo mes).
4. Geracao de Ranks Cross-Seccionais de forma percentual (.rank(axis=1)).
5. Selecao dinamica dos Quintis de Vencedores (Top 20%) e Perdedores (Bottom 20%).
6. Exibicao didatica das carteiras geradas em uma data especifica.
"""

import sys
import os
import pandas as pd
import numpy as np

def executar_aula_3():
    print("=" * 60)
    print("AULA 3: CONSTRUÇÃO DOS SINAIS E PORTFÓLIOS QUANTITATIVOS")
    print("=" * 60)
    
    # 1. Leitura do banco de dados local cacheado
    caminho_csv = "../ibovespa_precos_limpos.csv"
    if not os.path.exists(caminho_csv):
        print(f"[ERRO] Arquivo '{caminho_csv}' nao encontrado.")
        print("Por favor, execute o script da Aula 2 primeiro para gerar a base de dados!")
        return
        
    print("[INFO] Carregando cotaçoes historicas da base local...")
    precos = pd.read_csv(caminho_csv, index_col=0, parse_dates=True)
    print(f"[SUCESSO] Base de dados carregada! Ativos: {precos.shape[1]}, Dias: {precos.shape[0]}")
    
    # 2. Reamostragem Mensal ('ME' - Month End)
    # Estrategias de Momentum costumam rebalancear mensalmente. Por isso, 
    # reamostramos os precos diarios para o ultimo dia de cada mes.
    print("\n[ENGENHARIA] Reamostrando precos diarios para frequencia mensal (ME)...")
    precos_mensais = precos.resample('ME').last()
    print(f"[SUCESSO] Precos reamostrados! Total de meses: {precos_mensais.shape[0]}")
    
    # 3. Calculo do Sinal: Momentum 12-1
    # Literatura academica (e a banca do Itau) sabe que o ultimo mes (t-1) costuma 
    # sofrer reversao a media de curto prazo (ruido). 
    # Por isso, medimos o retorno acumulado dos meses t-12 ate t-1.
    # Em Pandas, isso e elegantemente calculado via shift():
    print("\n[MATEMATICA] Calculando o sinal de Momentum 12-1 (Janela 12 a 1)...")
    preco_t_1 = precos_mensais.shift(1)  # Preco no fim do mes anterior
    preco_t_12 = precos_mensais.shift(12)  # Preco de 12 meses atras
    
    # Retorno Acumulado 12-1
    retornos_lookback = (preco_t_1 / preco_t_12) - 1
    
    # 4. Ranks Cross-Seccionais Vetorizados
    # Ranquear os ativos a cada mes de forma percentual (de 0 a 1)
    # axis=1 calcula o ranking de cada acao na linha (naquele mes especifico)
    print("[MATEMATICA] Gerando rankings cross-seccionais percentuais mensais...")
    ranks = retornos_lookback.rank(axis=1, pct=True)
    
    # 5. Selecao de Portfolios (Quintil Superior vs. Quintil Inferior)
    # Quintil Superior: acoes com rank >= 0.8 (Top 20% Winners)
    # Quintil Inferior: acoes com rank <= 0.2 (Bottom 20% Losers)
    print("\n[PORTFOLIO] Identificando pesos das carteiras Long (Comprada) e Short (Vendida)...")
    
    # Inicializa matrizes de pesos com zeros
    pesos_winners = pd.DataFrame(0.0, index=ranks.index, columns=ranks.columns)
    pesos_losers = pd.DataFrame(0.0, index=ranks.index, columns=ranks.columns)
    
    # Para cada mes, distribuimos pesos iguais (equal-weighted) entre as acoes selecionadas
    for data in ranks.index:
        linha_ranks = ranks.loc[data]
        if linha_ranks.isna().all():
            continue
            
        # Filtros de selecao
        vencedores = linha_ranks[linha_ranks >= 0.8].index
        perdedores = linha_ranks[linha_ranks <= 0.2].index
        
        # Atribuindo pesos iguais (1 / numero_de_acoes)
        if len(vencedores) > 0:
            pesos_winners.loc[data, vencedores] = 1.0 / len(vencedores)
        if len(perdedores) > 0:
            pesos_losers.loc[data, perdedores] = 1.0 / len(perdedores)
            
    # 6. Exibicao de um Exemplo Real (Alt + Tab para os alunos!)
    # Vamos mostrar as carteiras selecionadas no fim de Dezembro de 2024
    data_exemplo = "2024-12-31"
    
    # Converte data_exemplo para datetime
    dt_exemplo = pd.to_datetime(data_exemplo)
    # Encontra a data mais proxima do fim do mes de dezembro de 2024 na base de dados
    data_efetiva = ranks.index[ranks.index.get_indexer([dt_exemplo], method='nearest')[0]]
    
    print("\n" + "=" * 60)
    print(f"[EXTRATO] CARTEIRA NO FECHAMENTO DE: {data_efetiva.strftime('%d/%m/%Y')}")
    print("=" * 60)
    
    sinal_mes = retornos_lookback.loc[data_efetiva] * 100
    rank_mes = ranks.loc[data_efetiva]
    
    df_exemplo = pd.DataFrame({
        'Retorno_12_1_%': sinal_mes,
        'Rank_Percentual': rank_mes
    }).dropna().sort_values(by='Rank_Percentual', ascending=False)
    
    # Filtra as selecionadas
    top_winners = df_exemplo[df_exemplo['Rank_Percentual'] >= 0.8]
    bottom_losers = df_exemplo[df_exemplo['Rank_Percentual'] <= 0.2]
    print(f"\n[LONG] CARTEIRA COMPRADA (WINNERS - TOP 20%) - Total: {len(top_winners)} acoes:")
    for ticker in top_winners.index:
        print(f"  - {ticker}: Retorno Acumulado = {df_exemplo.loc[ticker, 'Retorno_12_1_%']:.2f}%, Rank = {df_exemplo.loc[ticker, 'Rank_Percentual']:.2f}")
        
    print(f"\n[SHORT] CARTEIRA VENDIDA/EVITADA (LOSERS - BOTTOM 20%) - Total: {len(bottom_losers)} acoes:")
    for ticker in reversed(bottom_losers.index):
        print(f"  - {ticker}: Retorno Acumulado = {df_exemplo.loc[ticker, 'Retorno_12_1_%']:.2f}%, Rank = {df_exemplo.loc[ticker, 'Rank_Percentual']:.2f}")
        
    # --- NOVO EXPORT EXCEL E CSV DA CARTEIRA ---
    print("\n[EXPORT] Salvando carteira de Dezembro de 2024 em planilhas...")
    csv_path = "aula_3_carteira_dezembro_2024.csv"
    xlsx_path = "aula_3_carteira_dezembro_2024.xlsx"
    df_exemplo.to_csv(csv_path)
    df_exemplo.to_excel(xlsx_path)
    print(f"  - Planilha CSV:   {os.path.abspath(csv_path)}")
    print(f"  - Planilha Excel: {os.path.abspath(xlsx_path)}")
    
    # --- NOVO GRÁFICO DA CARTEIRA ---
    print("\n[GRAFICO] Renderizando grafico dos extremos de momentum em Dezembro de 2024...")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 6))
    
    # Selecionamos os 5 melhores e 5 piores para exibir didaticamente no grafico
    df_extremos = pd.concat([df_exemplo.head(5), df_exemplo.tail(5)]).sort_values(by='Retorno_12_1_%')
    # Usando cores institucionais do Itau/Impact
    cores_grafico = ['#A31515' if r < 0 else '#1B58A3' for r in df_extremos['Retorno_12_1_%']]
    
    plt.barh(df_extremos.index, df_extremos['Retorno_12_1_%'], color=cores_grafico, alpha=0.8)
    plt.axvline(0, color='#EC7014', linestyle='-', linewidth=1.5)
    plt.title('Extremos de Momentum (Sinal 12-1) no Fechamento de 31/12/2024', fontsize=12, fontweight='bold', color='#0A192F')
    plt.xlabel('Retorno Acumulado 12-1 (%)', fontsize=10)
    plt.ylabel('Ticker do Ativo', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    
    img_path = "aula_3_carteira_dezembro_2024.png"
    plt.savefig(img_path, dpi=300)
    print(f"[SUCESSO] Grafico da carteira salvo em: {os.path.abspath(img_path)}")
    
    # --- REFLEXÃO QUANT ---
    print("\n" + "-" * 60)
    print("[REFLEXAO QUANT] COMPREENDENDO OS SINAIS DE MOMENTUM")
    print("-" * 60)
    print("1. POR QUE CMIG4 E WEGE3 ESTAO NO TOPO?")
    print("   Ambas apresentaram forte momentum de alta acumulada ao longo de 2024. Segundo a teoria")
    print("   comportamental, investidores demoram a processar resultados corporativos espetaculares")
    print("   (viés de ancoragem), gerando uma alta gradual e continuada que a nossa carteira captura.")
    print("2. POR QUE EXCLUIR O ULTIMO MES (12-1)?")
    print("   A exclusao do ultimo mes neutraliza o efeito de reversao a media de curtissimo prazo,")
    print("   garantindo que o robô nao compre acoes que subiram devido a puro fluxo temporario de liquidez.")
    print("-" * 60)
    
    print("\n[SUCESSO] Sinais calculados com exito. Carteiras prontas para simular!")
    print("=" * 60)

if __name__ == "__main__":
    executar_aula_3()
