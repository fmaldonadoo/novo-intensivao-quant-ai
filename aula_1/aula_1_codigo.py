# -*- coding: utf-8 -*-
"""
ImpactUFSCar - Curso de Finanças Quantitativas (Desafio Quant AI Itaú)
Aula 1: O Universo Quant & O Desafio Itaú (Código Prático)

Este script introduz o básico de manipulação de séries temporais financeiras:
1. Verificação e instalação automática de dependências (Garantia de Funcionamento!).
2. Download de dados históricos da PETR4 via Yahoo Finance.
3. Cálculo e comparação de Retornos Simples vs. Retornos Logarítmicos.
4. Análise estatística descritiva dos retornos (Média, Volatilidade, Curtose, Assimetria).
5. Visualização gráfica dos preços e distribuição de retornos.
"""

import sys
import subprocess

# --- GARANTIA DE FUNCIONAMENTO: Instalação automática de dependências ---
def verificar_dependencias():
    pacotes = ["pandas", "numpy", "yfinance", "matplotlib", "openpyxl"]
    ausentes = []
    for pacote in pacotes:
        try:
            __import__(pacote)
        except ImportError:
            ausentes.append(pacote)
    if ausentes:
        print(f"[INFO] Pacotes ausentes detectados: {ausentes}")
        print("Instalando pacotes automaticamente para que tudo funcione sem complicacoes...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install"] + ausentes)
            print("[SUCESSO] Todos os pacotes foram instalados com sucesso!\n")
        except Exception as e:
            print(f"[ERRO] Erro ao instalar automaticamente: {str(e)}")
            print("Por favor, tente instalar manualmente via prompt: pip install " + " ".join(ausentes))
            sys.exit(1)

# Executa a verificação antes de importar as bibliotecas
verificar_dependencias()

# Importando as bibliotecas necessárias
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import os

def executar_aula_1():
    print("=" * 60)
    print("AULA 1: MANIPULAÇÃO DE DADOS E RETORNOS FINANCEIROS")
    print("=" * 60)
    
    # 1. Definição do Ativo e Período (10 anos para um backtest robusto!)
    ticker = "PETR4.SA"  # .SA indica mercado brasileiro no Yahoo Finance
    inicio = "2016-01-01"
    fim = "2026-01-01"
    
    print(f"[DOWNLOAD] Baixando dados historicos de {ticker} de {inicio} ate {fim}...")
    # Baixamos os preços ajustados (Adjusted Close), que refletem dividendos e desdobramentos
    dados = yf.download(ticker, start=inicio, end=fim)
    
    # Verificação de segurança
    if dados.empty:
        print("[ERRO] Erro ao baixar dados! Verifique sua conexao com a internet.")
        return
        
    # Compatibilidade com novas versões do yfinance (achata MultiIndex se necessário)
    if isinstance(dados.columns, pd.MultiIndex):
        dados.columns = dados.columns.get_level_values(0)
        
    # Identifica a coluna correta de fechamento ajustado (novas versões usam 'Close' como padrão ajustado)
    col_fechamento = 'Adj Close' if 'Adj Close' in dados.columns else 'Close'
        
    print(f"[SUCESSO] Download concluido! Total de dias de negociacao: {len(dados)}")
    print("\n[INFO] Primeiras 5 linhas do DataFrame obtido:")
    # Garantindo exibição limpa independentemente da versão do Pandas
    print(dados[col_fechamento].head())
    
    # Extraímos apenas o preço de fechamento ajustado
    precos = dados[col_fechamento].copy()
    
    # 2. Cálculo dos Retornos
    print("\n[MATEMATICA] Calculando retornos simples e logaritmicos...")
    
    # Retorno Simples: R_t = (P_t - P_{t-1}) / P_{t-1}
    # Em Pandas: precos.pct_change()
    retornos_simples = precos.pct_change()
    
    # Retorno Logarítmico: r_t = ln(P_t / P_{t-1}) = ln(P_t) - ln(P_{t-1})
    # Em Pandas/Numpy: np.log(precos / precos.shift(1))
    retornos_log = np.log(precos / precos.shift(1))
    
    # Criamos um DataFrame consolidado para facilitar a análise
    df_retornos = pd.DataFrame({
        'Preco_Ajustado': precos,
        'Retorno_Simples': retornos_simples,
        'Retorno_Log': retornos_log
    })
    
    # Removemos a primeira linha porque o primeiro dia não tem retorno (NaN)
    df_retornos = df_retornos.dropna()
    
    # 3. Estatística Descritiva (O que a banca do Itaú ama analisar!)
    print("\n[ESTATISTICA] Analise Estatistica dos Retornos Diarios (Log):")
    media_diaria = df_retornos['Retorno_Log'].mean()
    vol_diaria = df_retornos['Retorno_Log'].std()
    assimetria = df_retornos['Retorno_Log'].skew()
    curtose = df_retornos['Retorno_Log'].kurtosis()
    
    # Anualizando as métricas (Assumimos ~252 dias úteis de negociação no ano no Brasil)
    media_anual = media_diaria * 252
    vol_anual = vol_diaria * np.sqrt(252)
    
    print(f"  - Media Diaria:          {media_diaria:.6f} ({media_diaria*100:.4f}%)")
    print(f"  - Media Anualizada:      {media_anual:.4f} ({media_anual*100:.2f}%)")
    print(f"  - Volatilidade Diaria:   {vol_diaria:.6f} ({vol_diaria*100:.4f}%)")
    print(f"  - Volatilidade Anual:    {vol_anual:.4f} ({vol_anual*100:.2f}%)")
    print(f"  - Assimetria (Skewness): {assimetria:.4f} (Se < 0, cauda esquerda e mais longa - risco de quedas bruscas)")
    print(f"  - Curtose (Kurtosis):    {curtose:.4f} (Se > 0, cauda e gorda/leptocurtica - mais eventos extremos do que a Normal)")
    
    # --- REFLEXÃO QUANT ---
    print("\n" + "-" * 60)
    print("[REFLEXAO QUANT] POR QUE A CURTOSE E A ASSIMETRIA IMPORTAM NO DESAFIO ITAU?")
    print("-" * 60)
    print("1. CAUDAS GORDAS (LEPTOCURTOSE):")
    print(f"   A PETR4 possui uma curtose excessiva de {curtose:.4f}. Em termos praticos, isso significa")
    print("   que a acao sofre de eventos extremos (quedas ou altas muito agressivas) com muito mais")
    print("   frequencia do que o modelo Gaussiano (Normal) preve. Modelos de risco tradicionais como")
    print("   o Value at Risk (VaR) parametrico subestimam severamente a chance de ruina nessas condicoes.")
    print("2. ASSIMETRIA NEGATIVA:")
    print(f"   A assimetria de {assimetria:.4f} confirma que os retornos diarios tem uma inclinacao de cauda")
    print("   para a esquerda. Traducao: quando o papel cai, a velocidade e magnitude tendem a ser mais")
    print("   violentas do que os dias de valorizacao (comportamento tipico de pânico de liquidez).")
    print("-" * 60)
    
    # 4. Salvamento do DataFrame em CSV e Excel (Didática solicitada!)
    print("\n[EXPORT] Salvando planilhas de retornos calculados localmente...")
    csv_path = "aula_1_retornos_petr4.csv"
    xlsx_path = "aula_1_retornos_petr4.xlsx"
    df_retornos.to_csv(csv_path)
    df_retornos.to_excel(xlsx_path)
    print(f"  - Planilha CSV:   {os.path.abspath(csv_path)}")
    print(f"  - Planilha Excel: {os.path.abspath(xlsx_path)}")
    
    # 5. Geração de Gráficos
    print("\n[GRAFICO] Renderizando graficos de analise...")
    fig, ax = plt.subplots(2, 1, figsize=(10, 8))
    
    # Gráfico 1: Preço Histórico Ajustado
    ax[0].plot(df_retornos.index, df_retornos['Preco_Ajustado'], color='#EC7014', label='Preco Ajustado PETR4')
    ax[0].set_title('Evolucao do Preco Ajustado da PETR4 (2016-2026)', fontsize=12, fontweight='bold', color='#0A192F')
    ax[0].set_ylabel('Preco (R$)', fontsize=10)
    ax[0].grid(True, linestyle='--', alpha=0.5)
    ax[0].legend()
    
    # Gráfico 2: Distribuição dos Retornos (Histograma vs Curva Normal Teórica)
    ax[1].hist(df_retornos['Retorno_Log'], bins=100, density=True, alpha=0.6, color='#0A192F', label='Histograma de Retornos')
    
    # Plotando uma Normal teórica por cima para comparar
    valores_x = np.linspace(df_retornos['Retorno_Log'].min(), df_retornos['Retorno_Log'].max(), 500)
    normal_teorica = (1 / (vol_diaria * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((valores_x - media_diaria) / vol_diaria) ** 2)
    ax[1].plot(valores_x, normal_teorica, color='#EC7014', linewidth=2, label='Normal Teorica')
    
    ax[1].set_title('Distribuicao dos Retornos Diarios vs. Curva Normal', fontsize=12, fontweight='bold', color='#0A192F')
    ax[1].set_xlabel('Retorno Diario (Logaritmico)', fontsize=10)
    ax[1].set_ylabel('Densidade de Probabilidade', fontsize=10)
    ax[1].grid(True, linestyle='--', alpha=0.5)
    ax[1].legend()
    
    plt.tight_layout()
    
    # Salvando a figura como imagem de alta resolucao local
    img_path = "aula_1_distribuicao_retornos.png"
    plt.savefig(img_path, dpi=300)
    print(f"[SUCESSO] Grafico de distribuicao salvo em: {os.path.abspath(img_path)}")
    
    print("[GRAFICO] Mostrando grafico na tela... Feche a janela do grafico para continuar.")
    plt.show()
    print("=" * 60)
    print("[SUCESSO] AULA 1 EXECUTADA COM SUCESSO! TUDO PRONTO PARA A PROXIMA AULA.")
    print("=" * 60)

if __name__ == "__main__":
    executar_aula_1()
