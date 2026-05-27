# 🚀 Curso Quant AI: Momentum no IBOVESPA (ImpactUFSCar)

Este repositório contém todo o material de apoio para o intensivão de Finanças Quantitativas da **ImpactUFSCar**, entidade estudantil voltada para a preparação de alunos para o **Desafio Quant AI do Itaú Asset**.

O curso é estruturado em **7 aulas de 50 a 60 minutos** que guiam os alunos passo a passo pela jornada de concepção, limpeza de dados, sinalização, simulação (backtest) e avaliação estatística de uma estratégia real e consagrada de mercado: **Momentum Cross-Seccional no IBOVESPA**.

---

## 🏫 Estrutura do Curso

O repositório está organizado por pastas para cada aula. Cada aula possui:
*   🐍 **Código Python (`aula_X_codigo.py`)**: Script autossuficiente e extensamente comentado que roda a etapa do dia.
*   📊 **Slides LaTeX (`slides_aula_X.tex` / `.pdf`)**: Apresentações profissionais em Beamer contendo a teoria de finanças (com linguagem acessível para computação/matemática), trechos do código exato e os resultados esperados.

```
aulas intensivao quant/
├── shared/
│   └── impact_style.sty       # Estilo LaTeX compartilhado (Beamer + listings)
├── README.md                  # Este arquivo
├── compilar_tudo.py           # Script para compilar todos os slides de uma vez
├── aula_1/                    # Aula 1: Universo Quant & Desafio Itaú (Intro)
├── aula_2/                    # Aula 2: Universo IBOVESPA & Engenharia de Dados Rigorosa
├── aula_3/                    # Aula 3: A Tese de Momentum & Ranks Cross-Seccionais
├── aula_4/                    # Aula 4: O Motor de Backtest Vetorizado
├── aula_5/                    # Aula 5: Avaliação de Performance & Risco do Itaú
├── aula_6/                    # Aula 6: Inovação Quant: Filtro de Regime SMA10
└── aula_7/                    # Aula 7: Inteligência Quant Avançada: Machine Learning & Relatório Final
```

---

## 🔄 O Processo de Pesquisa Quantitativa

O curso segue rigidamente o fluxo profissional de desenvolvimento de estratégias quantitativas utilizado por fundos de investimento e assets como a Itaú Asset Management:

```
1. Hipótese Teórica ──> 2. Coleta/Limpeza ──> 3. Construção do Sinal ──> 4. Backtest ──> 5. Avaliação ──> 6. IA & ML
```

1.  **Hipótese Teórica**: Identificar uma anomalia de mercado explicada por fatores de risco ou finanças comportamentais (Aula 1 e 3).
2.  **Coleta e Limpeza de Dados**: Ingestão de dados históricos livre de vieses e ajuste de eventos corporativos (Aula 2).
3.  **Construção do Sinal**: Modelagem matemática da força relativa das ações (ranks cross-seccionais) (Aula 3).
4.  **Backtest Vetorizado**: Simulação histórica com custos operacionais, corretagem e slippage realistas (Aula 4).
5.  **Avaliação Estatística**: Análise do Sharpe, volatilidade, drawdowns e correlações (Aula 5).
6.  **Inteligência Artificial & Machine Learning**: Calibração com filtros de regime de mercado tradicionais (SMA10) e aprendizado de máquina preditivo (Regressão Logística) para proteger capital (Aula 6 e 7).

---

## 💻 Como Executar os Códigos

Para que a experiência seja a mais suave possível, **todos os scripts Python são 100% autossuficientes**. Se o aluno não tiver as bibliotecas necessárias instaladas, o próprio script detectará e realizará a instalação automática em segundo plano!

### Pré-requisitos
*   **Python 3.8 ou superior** instalado.
*   Uma IDE (recomendado **VS Code** ou **Cursor**).

### Passo a Passo
1. Abra o VS Code na pasta da aula desejada (ex: `aula_1`).
2. Abra o arquivo `aula_1_codigo.py`.
3. Clique no botão de **Run** (Executar) ou digite no terminal da pasta:
   ```bash
   python aula_1_codigo.py
   ```
4. O terminal mostrará o passo a passo com prints explicativos e abrirá os gráficos gerados pela aula automaticamente.

---

## 📊 Como Compilar os Slides (LaTeX)

Se você for o ministrante das aulas ou quiser alterar os slides:
1. Certifique-se de ter um compilador de LaTeX instalado no sistema (como **TeX Live**, **MiKTeX** ou **Tectonic**).
2. Para compilar os slides de uma aula específica (ex: Aula 1):
   ```bash
   pdflatex -shell-escape slides_aula_1.tex
   ```
3. Alternativamente, execute o script global `compilar_tudo.py` na raiz do repositório para compilar e atualizar todos os PDFs das 7 aulas em lote:
   ```bash
   python compilar_tudo.py
   ```

---

## 💡 Dicas de Sucesso para o Desafio Itaú Quant AI

A banca do Itaú Asset avalia centenas de trabalhos. Para se destacar, o grupo deve focar em:
1.  **Rigor Metodológico**: Evite de todas as formas o *Lookahead Bias* (viés de olhar para o futuro) e o *Survivorship Bias* (viés de sobrevivência). Nós ensinamos como mitigar ambos na Aula 2, 3 e 4.
2.  **Custos Reais de Negociação**: Um backtest sem custos parece maravilhoso no papel, mas é impossível de rodar na prática. Na Aula 4, mostramos como modelar custos de forma realista (corretagem e taxas B3) para ganhar a confiança dos gestores.
3.  **Foco em Risco, não só em Retorno**: A banca não quer ver o portfólio que rendeu mais, mas sim o portfólio que obteve o maior retorno ajustado ao risco (*Sharpe Ratio*) e com drawdowns sob controle (Aula 5).
4.  **Inovação Quant (Filtros de Risco e ML)**: Ir além do momentum bruto aplicando filtros de regime tático baseados em médias móveis clássicas (Aula 6) ou modelos preditivos de Inteligência Artificial (Aula 7). Isso mostra excelente maturidade intelectual!

---

*Desenvolvido com carinho para a **ImpactUFSCar** e para impulsionar a comunidade de finanças quantitativas e IA no Brasil! 🚀*
