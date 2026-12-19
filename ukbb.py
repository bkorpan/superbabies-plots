import multiprocessing
import os

import hail
import pandas as pd
import numpy as np

import util


# Fraction of the memory available at pool start that hail JVM heaps may use in total. The
# heap limit is a cap, not a reservation, so this mostly matters when many worker JVMs run at
# once next to a parent process already holding a lot of data.
HAIL_MEMORY_FRACTION = float(os.environ.get('HAIL_MEMORY_FRACTION', 0.75))
# Smallest JVM heap to give a hail worker; bounds how many workers a machine spawns. Filtering
# the largest ~16k-SNP patterns out of a BlockMatrix needs several GB of heap; with too small a
# heap the JVM's request handler dies and hail retries the same job forever.
HAIL_MIN_WORKER_MEMORY_GB = 12
# Memory a worker JVM uses beyond its heap limit (metaspace, threads, native buffers).
HAIL_WORKER_OVERHEAD_GB = 1.5
# LD matrices on the real-GWAS path are large and heavy-tailed: filtering CAD's largest clump
# (27.8k SNPs) needs ~20 GB of heap, and the +-10 Mb row fetches for linked clumps needed more
# than 36 GB. Each worker therefore gets at least this fraction of usable memory, so machines
# with a lot of memory run fewer, larger workers. Heaps are never overcommitted: under load,
# G1 grows every worker's heap toward its cap, so the caps must fit in RAM together.
HAIL_WORKER_HEAP_FRACTION = float(os.environ.get('HAIL_WORKER_HEAP_FRACTION', 0.25))

PAN_UKB_BUCKET = 's3a://pan-ukb-us-east-1'


@util.cache_ignore
def get_hadoop_version():
    """Hadoop version bundled with the installed pyspark, so the S3 connector matches it exactly."""
    import glob
    import pyspark
    jars = glob.glob(os.path.join(os.path.dirname(pyspark.__file__), 'jars', 'hadoop-client-api-*.jar'))
    if jars:
        return os.path.basename(jars[0])[len('hadoop-client-api-'):-len('.jar')]
    return '3.3.4'


@util.cache_ignore
def check_java():
    """Fail early with a clear message if the JVM hail is about to launch is unsupported."""
    import re
    import subprocess
    java = os.path.join(os.environ['JAVA_HOME'], 'bin', 'java') if os.environ.get('JAVA_HOME') else 'java'
    try:
        out = subprocess.run([java, '-version'], capture_output=True, text=True).stderr
    except FileNotFoundError:
        raise RuntimeError(f"java not found at '{java}'; activate the project environment (see README.md)")
    match = re.search(r'version "(\d+)(?:\.(\d+))?', out)
    major = int(match.group(1)) if match else 0
    if major == 1:
        major = int(match.group(2))
    if major not in (8, 11, 17):
        raise RuntimeError(
            f"Java {major} found at '{java}', but hail/Spark 3.5 require Java 11 (8 or 17 also work). "
            "Activate the project environment so JAVA_HOME points at its JDK (see README.md)."
        )


@util.cache_ignore
def get_hail_pool_config(max_processes):
    """
    Choose (num_processes, cores_per_process, memory_gb_per_process) for a pool of hail worker
    processes, each of which runs its own JVM: the heaps fit in RAM together, each is at least
    HAIL_MIN_WORKER_MEMORY_GB and HAIL_WORKER_HEAP_FRACTION of usable memory, and the Spark
    threads add up to roughly the CPU count. Only affects speed and memory use, not results.
    """
    cpu_count = util.get_cpu_count()
    usable_gb = util.get_available_memory_gb() * HAIL_MEMORY_FRACTION
    min_heap_gb = max(HAIL_MIN_WORKER_MEMORY_GB, usable_gb * HAIL_WORKER_HEAP_FRACTION - HAIL_WORKER_OVERHEAD_GB)
    num_processes = max(1, min(max_processes, cpu_count, int(usable_gb // (min_heap_gb + HAIL_WORKER_OVERHEAD_GB))))
    cores_per_process = max(1, cpu_count // num_processes)
    memory_gb_per_process = max(1, int(usable_gb / num_processes - HAIL_WORKER_OVERHEAD_GB))
    return num_processes, cores_per_process, memory_gb_per_process


@util.cache_ignore
def hail_init(memory_gb=None, cores=None):
    check_java()

    if memory_gb is None:
        memory_gb = max(1, int(util.get_available_memory_gb() * HAIL_MEMORY_FRACTION))
    if cores is None:
        cores = util.get_cpu_count()

    os.makedirs('working_dir/logs/hail', exist_ok=True)
    hail.init(quiet=True, log=f"working_dir/logs/hail/hail-{os.getpid()}.log", master=f'local[{cores}]', spark_conf={
        # S3 connector matching the bundled Hadoop; fetched once from Maven Central into ~/.ivy2
        'spark.jars.packages': f'org.apache.hadoop:hadoop-aws:{get_hadoop_version()}',
        # The Pan-UKB bucket is public; no AWS account or instance role is needed
        'spark.hadoop.fs.s3a.aws.credentials.provider': 'org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider',
        'spark.driver.memory': f'{memory_gb}g',
        'spark.ui.showConsoleProgress': 'false',
    })


@util.cache_ignore
def ensure_hail_jars():
    """
    Download the S3 connector jars (if not already cached) from a single process before a pool
    of hail workers starts, so concurrent JVMs don't race on the ivy cache.
    """
    ivy_dir = os.environ.get('SPARK_IVY_DIR', os.path.expanduser('~/.ivy2'))
    jar = os.path.join(ivy_dir, 'jars', f'org.apache.hadoop_hadoop-aws-{get_hadoop_version()}.jar')
    if not os.path.exists(jar):
        call_hail_fn(_noop, ())


@util.cache_ignore
def _noop():
    pass


def call_hail_fn(hail_fn, args):
    with multiprocessing.get_context('fork').Pool(1, initializer=hail_init) as pool:
        retval = pool.apply(hail_fn, args=args)
    return retval


@util.cache_ignore
def hail_pool(max_processes):
    """A pool of hail worker processes sized for this machine. See get_hail_pool_config."""
    ensure_hail_jars()
    num_processes, cores, memory_gb = get_hail_pool_config(max_processes)
    print(f"hail pool: {num_processes} processes x {cores} cores x {memory_gb}g")
    return multiprocessing.get_context('fork').Pool(num_processes, initializer=hail_init, initargs=(memory_gb, cores))


def _get_idx_df(pop):
    idx_table = hail.read_table(f'{PAN_UKB_BUCKET}/ld_release/UKBB.{pop}.ldadj.variant.ht')
    idx_table = idx_table.annotate(chr=idx_table.locus.contig, pos=idx_table.locus.position)
    idx_table = idx_table.annotate(ref=idx_table.alleles[0], alt=idx_table.alleles[1])
    idx_table = idx_table.key_by('rsid').select('chr', 'pos', 'ref', 'alt', 'AF', 'idx')
    idx_df = idx_table.to_pandas()

    idx_df = idx_df.rename(columns={'AF':'af'})

    # Keep chromosomes as strings consistently throughout the codebase
    idx_df['chr'] = idx_df['chr'].astype(str)

    idx_df.insert(0, 'gfid', idx_df.apply(lambda row: f"{row['chr']}:{row['pos']}:{row['ref']}:{row['alt']}", axis=1))

    idx_df = idx_df.sort_values(by='idx').reset_index(drop=True)
    return idx_df


def get_idx_df(pop):
    return util.get_cached(call_hail_fn)(_get_idx_df, (pop,))


def get_maf_filtered_idx_df(pop, maf_cutoff):
    idx_df = get_idx_df(pop)
    return idx_df[abs(idx_df['af'] - .5) <= .5 - maf_cutoff].copy()


def get_ld_mtx_hail(pop):
    return hail.linalg.BlockMatrix.read(f'{PAN_UKB_BUCKET}/ld_release/UKBB.{pop}.ldadj.bm')


def _get_ld_mtx(idxs, pop):
    ld_mtx_hail = get_ld_mtx_hail(pop)
    ld_mtx = ld_mtx_hail.filter(idxs, idxs).to_numpy()

    ld_mtx = ld_mtx + ld_mtx.T - np.diag(np.diag(ld_mtx))
    np.fill_diagonal(ld_mtx, 1)
    return ld_mtx


def get_ld_mtx(idxs, pop):
    return util.get_cached(call_hail_fn)(_get_ld_mtx, (idxs, pop))


def _get_ld_mtxs(idxs_list, pop, max_processes):
    args_list = [(idxs, pop) for idxs in idxs_list]

    with hail_pool(max_processes) as pool:
        ld_mtxs = pool.starmap(_get_ld_mtx, args_list, chunksize=1)

    return ld_mtxs


def get_ld_mtxs(idxs_list, pop, max_processes):
    """
    LD matrices for each list of variant indices, as read-only memory maps of .npy files next to
    the pickle cache. Memory-mapped, they live in the page cache rather than in anonymous memory,
    so the kernel can drop and re-read them under pressure instead of running out of memory: a
    simulation holds tens of GB of pattern matrices while each of its workers needs tens more.
    """
    ignore_args = ["max_processes"]
    key = util.get_cache_key(_get_ld_mtxs, ignore_args, (idxs_list, pop, max_processes), {})
    npy_dir = os.path.join(util.CACHE_DIR, key + "_npy")

    if not os.path.isdir(npy_dir):
        ld_mtxs = util.get_cached(_get_ld_mtxs, ignore_args=ignore_args)(idxs_list, pop, max_processes)
        tmp_dir = npy_dir + ".part"
        os.makedirs(tmp_dir, exist_ok=True)
        for i, ld_mtx in enumerate(ld_mtxs):
            np.save(os.path.join(tmp_dir, f"{i}.npy"), ld_mtx)
        del ld_mtxs
        os.rename(tmp_dir, npy_dir)

    return [np.load(os.path.join(npy_dir, f"{i}.npy"), mmap_mode='r') for i in range(len(idxs_list))]


def _get_ld_rows(row_idxs, start_idx, end_idx, pop):
    ld_mtx_hail = get_ld_mtx_hail(pop)

    upper_mtx = ld_mtx_hail.filter_rows(row_idxs)[:, row_idxs[0] : end_idx + 1].to_numpy()
    lower_mtx = ld_mtx_hail.filter_cols(row_idxs)[start_idx : row_idxs[-1] + 1, :].to_numpy().T

    upper_mtx = np.pad(upper_mtx, ((0, 0), (row_idxs[0] - start_idx, 0)), mode='constant')
    lower_mtx = np.pad(lower_mtx, ((0, 0), (0, end_idx - row_idxs[-1])), mode='constant')

    diagonal = np.zeros(upper_mtx.shape)
    for i, row_idx in enumerate(row_idxs):
        diagonal[i, row_idx - start_idx] = 1

    ld_rows_mtx = upper_mtx + lower_mtx - diagonal

    return ld_rows_mtx


def _get_linked_clump_dfs(idxs_list, r2_cutoff, pop, max_processes, padding_radius=10_000_000):
    idx_df = get_idx_df(pop)

    chr_groups = {}
    for c, df_c in idx_df.groupby('chr'):
        chr_groups[c] = df_c

    args_list = []

    for idxs in idxs_list:
        first_row = idxs[0]
        last_row  = idxs[-1]

        chrom     = idx_df.iloc[first_row]['chr']
        start_pos = idx_df.iloc[first_row]['pos'] - padding_radius
        end_pos   = idx_df.iloc[last_row]['pos']  + padding_radius

        chr_df = chr_groups[chrom]

        start_idx_loc = chr_df['pos'].searchsorted(start_pos, side='left')
        end_idx_loc   = chr_df['pos'].searchsorted(end_pos,   side='right')
        snps = chr_df.iloc[start_idx_loc:end_idx_loc]

        start_idx = int(snps['idx'].min())
        end_idx   = int(snps['idx'].max())

        args_list.append((idxs, start_idx, end_idx, pop))

    with hail_pool(max_processes) as pool:
        ld_rows_mtxs = pool.starmap(_get_ld_rows, args_list, chunksize=1)

    clump_dfs = []

    for clump_idx, (ld_rows_mtx, args) in enumerate(zip(ld_rows_mtxs, args_list)):
        start_snp_idx = args[1]
        linked_snp_idxs = np.where(np.max(ld_rows_mtx**2, axis=0) > r2_cutoff)[0] + start_snp_idx
        clump_df = idx_df.iloc[linked_snp_idxs]
        clump_dfs.append(clump_df)

    return clump_dfs


def get_linked_clump_dfs(clump_dfs, r2_cutoff, pop, max_processes):
    idxs_list = [clump_df['idx'].to_list() for clump_df in clump_dfs]
    return util.get_cached(_get_linked_clump_dfs, ignore_args=["max_processes"])(idxs_list, r2_cutoff, pop, max_processes)


def _get_linkage_to_snp(snp_idx, other_idxs, pop):
    less_or_eq_idxs = [idx for idx in other_idxs if idx <= snp_idx]
    greater_idxs = [idx for idx in other_idxs if idx > snp_idx]

    ld_mtx_hail = get_ld_mtx_hail(pop)

    left_snps_mtx = ld_mtx_hail.filter(less_or_eq_idxs, [snp_idx]).to_numpy().T
    right_snps_mtx = ld_mtx_hail.filter([snp_idx], greater_idxs).to_numpy()

    ld_arr = np.concatenate((left_snps_mtx[0], right_snps_mtx[0]))

    return ld_arr


def get_linkage_to_snp(df, snp_idx, pop):
    df = df.sort_values(by='idx')
    other_idxs = df['idx'].to_list()
    ld_arr = call_hail_fn(_get_linkage_to_snp, (snp_idx, other_idxs, pop))
    df['LD'] = ld_arr
    return df


def _get_ld_scores(pop):
    ld_score_ht = hail.read_table(f"{PAN_UKB_BUCKET}/ld_release/UKBB.{pop}.ldscore.ht")
    ld_score_df = ld_score_ht.key_by('rsid').select('ld_score').to_pandas()
    ld_scores = ld_score_df['ld_score'].copy()
    return ld_scores


def get_ld_scores(pop):
    return util.get_cached(call_hail_fn)(_get_ld_scores, (pop,))
