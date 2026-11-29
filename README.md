# Dashboard: ansiedade e prontidão de estudantes frente à IA

Dashboard em Dash (Plotly) com a análise exploratória e os resultados do estudo sobre a base FITPED
(1.205 registros de 1.146 estudantes, oito países, 2022 a 2024).

## Como executar

Requer Python 3.9 ou mais novo. Use um ambiente virtual (necessário em Debian e Ubuntu, que bloqueiam
`pip install` no Python do sistema).

**Linux e Mac**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Abra **http://127.0.0.1:8050** no navegador. Para encerrar, `Ctrl+C` no terminal.
No Debian ou Ubuntu, se o `venv` não existir: `sudo apt install python3-full`.

`requirements-lock.txt` traz as versões exatas com que o dashboard foi testado
(`pip install -r requirements-lock.txt`). Em produção: `gunicorn app:server`.

O aplicativo só lê os arquivos da pasta `data/` e usa apenas Dash, Plotly, pandas e NumPy.
Não treina modelos ao abrir.

## Publicar online (Railway)

O projeto traz um `Procfile` com o comando de produção (`gunicorn app:server`, escutando a porta que a plataforma define em `$PORT`).
O comando foi testado localmente; **a publicação no Railway em si não foi testada**.

1. Coloque a pasta do projeto em um repositório no GitHub (com `data/`, `assets/`, `Procfile` e `requirements.txt`).
2. No Railway: New Project, Deploy from GitHub repo, e escolha o repositório. A plataforma detecta o Python pelo `requirements.txt`.
3. Em Settings, Networking, gere um domínio público.
4. Não são necessárias variáveis de ambiente.

Confira na documentação do Railway as condições atuais do plano gratuito e a versão de Python usada.

## Páginas

| Página | Conteúdo |
|---|---|
| Visão geral | Respostas às duas perguntas de pesquisa e indicadores principais |
| Amostra e exploração | Filtros por país, curso, gênero e ano; escores, correlações, ansiedade por país e ano, tabela com alfa de Cronbach, ausências estruturais |
| Preparação dos dados | Variável-alvo por tercis, divisão treino e teste, decisões de pré-processamento |
| Modelos | Validação cruzada, teste de Wilcoxon, matriz de confusão, curvas ROC e relatório por classe (escolha do modelo) |
| Interpretabilidade | Importância SHAP, gráfico de pontos por classe, gráfico de dependência e consistência entre modelos |
| Subgrupos | F1-macro por país e curso, com intervalos de confiança por bootstrap |
| Perfis de estudantes | Silhueta, perfis para k de 2 a 6, perfis por país, convergência com a classe e verificação sem o construto A |
| Sobre | Fonte, método, origem de cada número, glossário e limitações |

## Regenerar os dados

Se a base ou o pipeline mudarem:

```bash
pip install -r requirements-prepare.txt
python prepare_data.py caminho/para/ai_literacy_data.csv
```

O script reproduz o pré-processamento e o treino do notebook `EDA_e_Preprocessamento_IA_Ansiedade`
e regrava `data/`.

## Origem dos números

- **Validação cruzada e Wilcoxon:** copiados das saídas do notebook executado no Colab (células 45 a 47).
  Não são recalculados, porque os folds do `StratifiedGroupKFold` variam entre versões do scikit-learn.
  Para atualizar, edite `cv_folds` e `wilcoxon` em `prepare_data.py`.
- **Métricas de teste, subgrupos, SHAP do XGBoost e do Random Forest:** reproduzidos com o pipeline do notebook;
  coincidem com as saídas dele.
- **SHAP do SVM:** posições da apresentação (KernelExplainer aproximado), fixas em `prepare_data.py`.
- **Intervalos de confiança dos subgrupos:** bootstrap com 1.000 reamostragens, calculado para o dashboard.
- **Perfis, silhueta e verificação sem o construto A:** código do notebook; as saídas da Parte II não estavam salvas no arquivo.

Diferença de arredondamento conhecida: a importância SHAP de CM no XGBoost aparece como 0,085 aqui e 0,086 na apresentação (valor real 0,0855).

## Limites

Associações em dados transversais e autorrelatados. Amostra de conveniência (57% da Eslováquia, 69% de cursos de TI).
Subgrupos pequenos têm estimativas instáveis. O modelo não serve como instrumento de decisão individual.
