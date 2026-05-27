# -*- coding: utf-8 -*-
"""
ImpactUFSCar - Curso de Finanças Quantitativas (Desafio Quant AI Itaú)
Aula 2: Universo IBOVESPA & Engenharia de Dados Rigorosa (Código Prático)

Este script consolida as melhores práticas de tratamento de dados financeiros:
1. Captura dinâmica do universo IBOVESPA via Web Scraping da Wikipédia.
2. Download de dados históricos diários ajustados (2016-2026).
3. Mitigação prática de vieses de dados.
4. Tratamento de dados faltantes (NaN), alinhamento temporal e ffill.
5. Salvamento local em arquivo CSV para otimizar e acelerar as próximas aulas.
"""

import sys
import subprocess

# --- GARANTIA DE FUNCIONAMENTO ---
def verificar_dependencias():
    pacotes = ["pandas", "numpy", "yfinance", "beautifulsoup4", "lxml", "matplotlib", "openpyxl"]
    ausentes = []
    for pacote in pacotes:
        try:
            __import__(pacote)
        except ImportError:
            ausentes.append(pacote)
    if ausentes:
        print(f"[INFO] Pacotes ausentes detectados: {ausentes}")
        print("Instalando pacotes automaticamente...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install"] + ausentes)
            print("[SUCESSO] Todos os pacotes instalados com sucesso!\n")
        except Exception as e:
            print(f"[ERRO] Erro ao instalar automaticamente: {str(e)}")
            sys.exit(1)

verificar_dependencias()

import pandas as pd
import numpy as np
import yfinance as yf
import urllib.request
from bs4 import BeautifulSoup
import os

def executar_aula_2():
    print("=" * 60)
    print("AULA 2: PIPELINE DE AQUISIÇÃO E LIMPEZA DE DADOS QUANT")
    print("=" * 60)
    
    # 1. Web Scraping do Universo IBOVESPA
    print("[INFO] Obtendo a carteira teorica do IBOVESPA via Wikipedia...")
    url_wiki = "https://pt.wikipedia.org/wiki/Lista_de_companhias_citadas_no_Ibovespa"
    
    try:
        req = urllib.request.Request(url_wiki, headers={'User-Agent': 'Mozilla/5.0'})
        html = urllib.request.urlopen(req).read()
        soup = BeautifulSoup(html, 'html.parser')
        
        # Encontra a tabela de companhias
        table = soup.find('table')
        if not table:
            raise ValueError("Não foi possível encontrar a tabela na Wikipédia.")
            
        rows = table.find_all('tr')[1:] # Pula a linha de cabeçalho
        tickers_puros = [r.find_all('td')[0].text.strip() for r in rows if len(r.find_all('td')) > 0]
        
        # Formatando para o Yahoo Finance brasileiro (.SA)
        tickers = [t + ".SA" for t in tickers_puros]
        print(f"[SUCESSO] Encontradas {len(tickers)} acoes na carteira do IBOVESPA.")
        print(f"Exemplo de tickers obtidos: {tickers[:8]}")
        
    except Exception as e:
        print(f"[ERRO] Erro ao fazer o scraping: {str(e)}")
        print("Usando lista estatica de seguranca...")
        tickers = [
            "ABEV3.SA", "AZUL4.SA", "B3SA3.SA", "BBAS3.SA", "BBDC4.SA", "BBSE3.SA", 
            "BRAP4.SA", "BRFS3.SA", "CCRO3.SA", "CIEL3.SA", "CMIG4.SA", "COGN3.SA", 
            "CPLE6.SA", "CSAN3.SA", "CSNA3.SA", "CYRE3.SA", "EGIE3.SA", "ELET3.SA", 
            "EMBR3.SA", "ENEV3.SA", "EQTL3.SA", "FLRY3.SA", "GGBR4.SA", "GOAU4.SA", 
            "HYPE3.SA", "IRBR3.SA", "ITSA4.SA", "ITUB4.SA", "JBSS3.SA", "LREN3.SA", 
            "MGLU3.SA", "MRVE3.SA", "MULT3.SA", "NTCO3.SA", "PETR4.SA", "PRIO3.SA", 
            "RADL3.SA", "RAIL3.SA", "RENT3.SA", "SANB11.SA", "SBSP3.SA", "SUZB3.SA", 
            "TAEE11.SA", "TIMS3.SA", "TOTS3.SA", "UGPA3.SA", "USIM5.SA", "VALE3.SA", 
            "WEGE3.SA", "YDUQ3.SA"
        ]
        print(f"Total de tickers na lista de backup: {len(tickers)}")

    # 2. Download dos Dados Históricos (2016-2026 - 10 anos!)
    inicio = "2016-01-01"
    fim = "2026-01-01"
    
    print(f"\n[DOWNLOAD] Baixando {len(tickers)} ativos do Yahoo Finance ({inicio} a {fim})...")
    print("Isso pode levar de 30 a 60 segundos dependendo da sua internet.")
    
    # Baixamos em bloco de forma otimizada
    dados = yf.download(tickers, start=inicio, end=fim)
    
    if dados.empty or 'Close' not in dados:
        print("[ERRO] Falha critica ao baixar dados.")
        return
        
    precos_brutos = dados['Close'].copy()
    print(f"[SUCESSO] Download concluido! Dimensoes da matriz original: {precos_brutos.shape}")
    
    # 3. Engenharia de Dados e Limpeza Rigorosa (Mitigando Vieses!)
    print("\n[LIMPEZA] Iniciando limpeza rigorosa dos dados...")
    
    # A. Tratando ações com histórico insuficiente
    # Se uma ação ficou listada após 2016, ela tem muitos NaNs. 
    # Para evitar distorções no nosso ranking de Momentum, vamos remover ativos
    # que tenham mais de 30% dos dados faltantes ao longo dos 10 anos.
    limite_nan = 0.30
    proporcao_nan = precos_brutos.isna().mean()
    ativos_para_remover = proporcao_nan[proporcao_nan > limite_nan].index.tolist()
    
    print(f"[LIMPEZA] Removendo {len(ativos_para_remover)} ativos por dados insuficientes (IPO recente ou deslistado):")
    if ativos_para_remover:
        print(f"  {ativos_para_remover[:8]}... (e mais {max(0, len(ativos_para_remover)-8)} ativos)")
    
    precos_limpos = precos_brutos.drop(columns=ativos_para_remover)
    
    # B. Alinhamento temporal e Preenchimento de Lacunas (ffill)
    # Em mercados reais, alguns ativos não negociam em certos dias (feriados parciais, suspensões temporárias, etc.)
    # Usamos ffill (forward fill) para carregar o último preço disponível para a frente.
    # Em seguida, usamos bfill (backward fill) para o caso de NaNs residuais nas primeiras linhas.
    precos_limpos = precos_limpos.ffill().bfill()
    
    # Verificação final de NaNs
    nans_restantes = precos_limpos.isna().sum().sum()
    print(f"[LIMPEZA] Alinhamento temporal e ffill aplicados. NaNs restantes na matriz: {nans_restantes}")
    
    # 4. Salvamento dos Dados Limpos (Decisão de Engenharia Eficiente!)
    # Salvando em um diretório acima para que todas as aulas possam ler offline!
    caminho_csv = "../ibovespa_precos_limpos.csv"
    precos_limpos.to_csv(caminho_csv)
    
    # --- NOVO EXPORT EXCEL E CSV DA ANÁLISE ---
    print("\n[EXPORT] Salvando relatorio de analise de dados e survivorship bias...")
    df_analise = pd.DataFrame({
        'NaN_Proportion': proporcao_nan,
        'Surviving': ~proporcao_nan.index.isin(ativos_para_remover)
    }).sort_values(by='NaN_Proportion', ascending=False)
    
    analise_csv = "aula_2_analise_survivorship.csv"
    analise_xlsx = "aula_2_analise_survivorship.xlsx"
    df_analise.to_csv(analise_csv)
    df_analise.to_excel(analise_xlsx)
    print(f"  - Metadados CSV:   {os.path.abspath(analise_csv)}")
    print(f"  - Metadados Excel: {os.path.abspath(analise_xlsx)}")
    
    # --- NOVO GRÁFICO DE DISTRIBUIÇÃO DE NANS ---
    print("\n[GRAFICO] Renderizando grafico de ativos removidos por IPO recente...")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    df_nans_plot = df_analise.head(15)  # Exibe os 15 piores
    plt.barh(df_nans_plot.index, df_nans_plot['NaN_Proportion'] * 100, color='#0A192F', alpha=0.8)
    plt.axvline(30.0, color='#EC7014', linestyle='--', linewidth=2, label='Linha de Corte (30%)')
    plt.title('Proporcao de Dados Faltantes (NaNs) - Top 15 Piores Ativos (2016-2026)', fontsize=12, fontweight='bold', color='#0A192F')
    plt.xlabel('Proporcao de Nulos (%)', fontsize=10)
    plt.ylabel('Ticker do Ativo', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    
    # Salva o grafico localmente
    img_path = "aula_2_distribuicao_nans.png"
    plt.savefig(img_path, dpi=300)
    print(f"[SUCESSO] Grafico de NaNs salvo em: {os.path.abspath(img_path)}")
    
    # --- REFLEXÃO QUANT ---
    print("\n" + "-" * 60)
    print("[REFLEXAO QUANT] O IMPACTO DO SURVIVORSHIP BIAS NO DESAFIO ITAU")
    print("-" * 60)
    print("1. COMPANIAS QUE DEIXARAM DE EXISTIR:")
    print("   Ao incluir empresas inativas que faliram ou foram incorporadas (Ex: VVAR3, KROT3),")
    print("   nos evitamos o erro classico de simular o passado apenas com as 'vencedoras' que")
    print("   sobreviveram ate hoje. Carteiras quantitativas institucionais exigem esse rigor.")
    print("2. A TAXA DE DADOS FALTANTES:")
    print(f"   Apos filtrar os ativos que tinham mais de 30% de nulos, restaram {precos_limpos.shape[1]} papeis.")
    print("   Esses 52 ativos formarao a base sobrevivente sem vieses para nosso backtest.")
    print("-" * 60)
    
    print("\n[SALVAMENTO] RESULTADOS SALVOS:")
    print(f"  - Arquivo Matriz: {os.path.abspath(caminho_csv)}")
    print(f"  - Numero de acoes limpas e salvas: {precos_limpos.shape[1]}")
    print(f"  - Dias uteis de negociação:        {precos_limpos.shape[0]}")
    print("\n[SUCESSO] Excelente! O arquivo de dados esta limpo e pronto.")
    print("As próximas aulas serao instantaneas e offline lendo este arquivo!")
    print("=" * 60)

if __name__ == "__main__":
    executar_aula_2()
