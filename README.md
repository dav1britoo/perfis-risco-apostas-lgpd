# PoC — Clusterização de perfis de risco em apostadores online sob a ótica da LGPD

Código da prova de conceito do TCC de Antonio Davi de Brito Oliveira (Engenharia da Computação, UNIFOR, 2026).

**Nenhum dado pessoal real é usado.** A base é sintética (N = 1.500, semente 42), gerada a partir de premissas
declaradas no dicionário `PARAMS` de `poc_apostas.py`. As premissas reproduzem a *direção* das associações relatadas
por Heirene et al. (2026), não as magnitudes do estudo original. Por isso, as métricas obtidas validam o pipeline,
e não o desempenho em apostadores reais.

## Como executar

```bash
pip install -r requirements.txt
python poc_apostas.py
```

Tempo aproximado: 5 minutos em um processador de 2 núcleos.

## Etapas

1. Geração da base sintética (modelo de fator latente).
2. Pré-processamento: imputação por mediana, log(1 + x) em variáveis assimétricas, escore Z.
3. K-Means (k = 2 a 8; cotovelo e silhueta) e caracterização de 3 perfis.
4. XGBoost × Random Forest em 4 configurações (30 dias / 6 meses, com e sem itens autodeclarados);
   SMOTE apenas no treino; validação cruzada estratificada 10-fold × 5; teste em 30% da base;
   limiar de Youden estimado fora da amostra no treino; IC 95% por bootstrap.
5. SHAP (global e individual) no XGBoost da configuração C3.
6. Análise de sensibilidade do efeito dos itens autodeclarados.

## Saídas

- `resultados/`: base sintética, métricas, perfis, importâncias SHAP, sensibilidade e `resumo.json`.
- `figuras/`: as seis figuras usadas nos capítulos 4 e 5 do TCC.
