# superbabies-plots

Simulations and plots of the expected effects of polygenic gene editing, using
[Pan-UKB](https://pan.ukbb.broadinstitute.org/) LD matrices (read straight from the
public `s3://pan-ukb-us-east-1` bucket via [hail](https://hail.is/)).

## Setup

Hail needs Java 11 (Spark 3.5 does not run on Java 21+), so the environment ships its own JDK:

```bash
conda env create -f environment.yml -p ./.env
conda activate ./.env        # also sets JAVA_HOME to the env's JDK
```

Anything else that provides Python 3.10–3.12 plus a Java 11 `JAVA_HOME` works too, with
`pip install -r requirements.txt`.

No AWS credentials are needed: the Pan-UKB bucket is read anonymously. The matching
`hadoop-aws` S3 connector is fetched once from Maven Central into `~/.ivy2` on first use.

## Running

```bash
python superbabies_plots.py
```

Plots are written to `output_dir/`. Everything expensive (Pan-UKB variant tables, LD
matrices, simulation results) is cached under `working_dir/cache/`, keyed by the source
code of the producing function (and everything it calls) plus its arguments, so re-runs are
fast and editing a function invalidates only what depends on it. Functions that only decide
*how* something is computed (process counts, JVM sizes, Java checks) are marked with
`@util.cache_ignore` so that tuning them does not throw away hours of cached fetches.

Random seeds are fixed, so a given set of parameters produces the same results on any
machine, up to floating-point differences between BLAS builds.

The plots that use real GWAS data (`get_real_edit_df`, the disease-risk plots) read summary
statistics from `working_dir/GWASes/`, named as in `gwas_info/<trait>.csv` (`ss_file_name`).
Fetch them with:

```bash
python fetch_gwases.py            # everything with a public source (~12 GB)
python fetch_gwases.py IQ cad     # or a subset
python fetch_gwases.py --check    # just confirm the URLs still respond
```

All of them come from public sources (GWAS Catalog FTP, CTG, CKDGen, Yang lab).
`working_dir/` is git-ignored.

## Resource usage

CPU count and physical memory are detected at run time; nothing needs to be tuned for a
particular machine. Concretely:

* Simulation workers: `cpu_count // 4` forked processes, each limited to
  `cpu_count // workers` BLAS threads (`superbabies_plots.get_default_num_processes`),
  reduced so that each worker fits in the memory available: the first simulation of each batch
  runs alone and its measured peak private memory (times `SIM_MEMORY_SAFETY`, default 1.5)
  sizes the pool for the rest. The pattern LD matrices (tens of GB for the six-ancestry plot)
  are memory-mapped `.npy` files in `working_dir/cache/`, shared by all workers through the
  page cache, so they don't count against that budget.
* Hail workers (LD-matrix fetches): each runs its own JVM. `ukbb.get_hail_pool_config`
  sizes the pool so that the heaps (plus ~1.5 GB per JVM overhead) sum to
  `HAIL_MEMORY_FRACTION` (default 0.75) of the memory available when the pool starts,
  each worker gets at least a 12 GB heap (the largest LD patterns need it), and Spark threads
  sum to roughly the CPU count. Real-GWAS LD fetches need very large heaps, so each worker
  also gets at least `HAIL_WORKER_HEAP_FRACTION` (default 0.25) of that memory; big
  machines run fewer, larger workers.

Set `HAIL_MEMORY_FRACTION` or `SIM_WORKER_MEMORY_GB` in the environment to adjust. None of
these settings affect the results, only speed and memory use.

## License

The code is released under the MIT License (see `LICENSE`). The GWAS summary statistics and
Pan-UKB data it downloads are not part of this repository and remain under their providers'
terms.
