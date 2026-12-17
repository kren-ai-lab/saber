# Saber documentation

Start with the [quickstart](../README.md) to install Saber and validate a model.

| I want to… | Read |
| --- | --- |
| Build a dataset, attach partitions or generate them with BioSieve | [Data and partitions](data_and_partitions.md) |
| Choose metrics and read predictions | [Metrics and evaluation](metrics_and_evaluation.md) |
| Optimize hyperparameters | [Tuning](tuning.md) |
| Compare representations, partitions and algorithms | [Benchmarking](benchmarking.md) |
| Save a model and predict with it later | [Persistence](persistence.md) |
| Describe a workflow in YAML or JSON | [Configuration](configuration.md) |
| Run Saber from the terminal | [CLI reference](cli.md) |
| Follow the guided ABP learning path | [Tutorial notebooks](../tutorials/README.md) |
| Explore complete workflows and plots | [Example notebooks](../examples/README.md) |
| Set up a checkout, change code and run checks | [Development guide](../DEVELOPMENT.md) |

## Python API help

The workflow functions live in the package root: `saber.train`,
`saber.cross_validate`, `saber.evaluate`, `saber.tune`,
`saber.benchmark` and `saber.predict`, plus `save_model`, `load_model`
and `run_config` (`load_config` lives in `saber.config`). Use Python help for the signatures and defaults
of your installed version:

```python
import saber
from saber import DatasetBundle

help(saber.cross_validate)
help(DatasetBundle)
```

To find an algorithm, browse the algorithm catalog, or run `saber models list`:

```python
from saber import ALGORITHMS
from saber.core import get_algorithm

[s.name for s in ALGORITHMS.values() if s.task == "classification" and s.provider == "sklearn"]
get_algorithm("random_forest_classifier").metadata()
```

Modules and names that start with `_` are internal.
