# compilar_tudo.py
# Script utilitário para compilar em lote todos os slides LaTeX (.tex) em PDFs (.pdf)
# e limpar os arquivos temporários gerados pelo LaTeX.

import os
import sys
import subprocess
import shutil

# Configura o stdout para UTF-8 para evitar problemas de codificação no terminal do Windows
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

def compilar_slides():
    diretorio_raiz = os.path.abspath(os.path.dirname(__file__))
    aulas = [f"aula_{i}" for i in range(1, 8)]
    
    print("=" * 60)
    print("[INICIO] INICIANDO COMPILAÇÃO DOS SLIDES DO CURSO (IMPACTUFSCAR)")
    print("=" * 60)
    
    sucessos = 0
    falhas = 0
    
    # Extensões temporárias do LaTeX que queremos limpar após compilação
    extensoes_temp = [".aux", ".log", ".nav", ".out", ".snm", ".toc", ".vrb"]
    
    for aula in aulas:
        pasta_aula = os.path.join(diretorio_raiz, aula)
        if not os.path.exists(pasta_aula):
            print(f"[AVISO] Pasta '{aula}' não encontrada. Pulando...")
            continue
            
        arquivo_tex = f"slides_{aula}.tex"
        caminho_tex = os.path.join(pasta_aula, arquivo_tex)
        
        if not os.path.exists(caminho_tex):
            print(f"[AVISO] Arquivo '{arquivo_tex}' não encontrado em '{aula}'. Pulando...")
            continue
            
        print(f"\n[INFO] Compilando: {aula}/{arquivo_tex} ...")
        
        try:
            # Executa pdflatex duas vezes para garantir que o sumário, links e paginação estejam perfeitos
            for i in range(2):
                resultado = subprocess.run(
                    ["pdflatex", "-interaction=nonstopmode", arquivo_tex],
                    cwd=pasta_aula,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True
                )
            
            # Verifica se o PDF foi criado com sucesso
            caminho_pdf = os.path.join(pasta_aula, f"slides_{aula}.pdf")
            if os.path.exists(caminho_pdf):
                print(f"[SUCESSO] Gerado: {aula}/slides_{aula}.pdf")
                sucessos += 1
            else:
                print(f"[ERRO] PDF não foi gerado para {aula}.")
                print(resultado.stdout[-500:]) # Mostra o final do log para depuração
                falhas += 1
                
        except Exception as e:
            print(f"[ERRO] Erro de execução ao tentar compilar {aula}: {str(e)}")
            falhas += 1
            
        # Limpeza de arquivos temporários do LaTeX para deixar a pasta limpa para o GitHub
        for ext in extensoes_temp:
            caminho_temp = os.path.join(pasta_aula, f"slides_{aula}{ext}")
            if os.path.exists(caminho_temp):
                try:
                    os.remove(caminho_temp)
                except Exception:
                    pass
                    
    print("\n" + "=" * 60)
    print("[RESUMO] RESUMO DA COMPILAÇÃO:")
    print(f"   - Compilados com sucesso: {sucessos}")
    print(f"   - Falhas na compilação:   {falhas}")
    print("=" * 60)

if __name__ == "__main__":
    compilar_slides()
