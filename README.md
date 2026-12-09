# Steam Price Predictor

Aplicação híbrida de estimativa de preços de jogos da Steam combinando **Machine Learning clássico (`scikit-learn`)**, **LLM com Tool Calling (FastAPI + Gemini)** e interface em **Next.js + TypeScript**.

## Arquitetura

- **`ml/`**: exploração de dados (`FronkonGames/steam-games-dataset`), limpeza, `StandardScaler`, `LinearRegression`, avaliação (`MAE` / `R²`) e exportação dos artefatos `.joblib`.
- **`api/`**: API em FastAPI que expõe a função de previsão como ferramenta (`Tool`) para o LLM extrair parâmetros em linguagem natural sem "chutar" preços diretamente.
- **`web/`**: chat interativo em Next.js + TypeScript exibindo a estimativa calculada e os atributos extraídos.

## Aprendizados e métricas

- Regressão linear simples obteve MAE próximo de US$ 5.00 e R² baixo nos dados brutos, evidenciando que atributos numéricos isolados explicam apenas parte da variação de preços na Steam (ótimo gancho para evoluir com features de gênero, `One-Hot Encoding` ou modelos baseados em árvores).
