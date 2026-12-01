<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">Train and Score scikit-learn Models in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-scikit-learn/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-scikit-learn/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-scikit-learn/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-scikit-learn?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/scikit-learn/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-scikit-learn</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

**Train and run machine-learning models in pure SQL.** `vgi-sklearn` exposes
[scikit-learn](https://scikit-learn.org/) to DuckDB as ordinary SQL functions —
so you can scale features, cluster, detect outliers, train a classifier, and
score new rows without leaving your query. No Python notebook, no CSV export, no
glue code: your table goes in, predictions come out, and the model can live in a
DuckDB column.

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/scikit-learn/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'sklearn' AS sklearn (
  TYPE vgi,
  LOCATION 'uvx --from git+https://github.com/Query-farm/vgi-scikit-learn@v0.4.0 vgi-sklearn'
);

-- Load the built-in iris dataset.
SELECT * FROM sklearn.datasets.iris() LIMIT 5;

-- Coefficient of determination over inline (actual, predicted) pairs.
SELECT sklearn.metrics.r2_score(actual, predicted)
FROM (VALUES (3.0, 2.5), (5.0, 5.1), (7.0, 6.8)) AS t(actual, predicted);

-- Fit a random-forest classifier on iris, then predict with the fitted
-- model.
SET VARIABLE iris_model = (
  SELECT model FROM sklearn.models.fit(
    (SELECT * FROM sklearn.datasets.iris()),
    estimator := 'random_forest_classifier',
    target := 'target'
  )
);
SELECT sample_id, prediction FROM sklearn.models.predict(
  (SELECT * FROM sklearn.datasets.iris()),
  model := getvariable('iris_model'),
  id := 'sample_id'
) LIMIT 5;
```

## Documentation

- **[Orchard: Train and Score scikit-learn Models](https://query.farm/products/orchard/connectors/scikit-learn/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/scikit-learn/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## License

MIT, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm
