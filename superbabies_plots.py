import os
import multiprocessing
from dataclasses import dataclass
from contextlib import contextmanager
from threading import Lock
from threadpoolctl import threadpool_limits

import numpy as np
import pandas as pd
pd.set_option('display.max_rows', 100)

import scipy.stats as stats
import imageio
import matplotlib, matplotlib.pyplot as plt
matplotlib.use('Agg')

import simulations as sim
import editing
import util
import ukbb
import plots
import finemap_trait


# Constants
Rtt_IQ = 0.900   # test-retest reliability of a full IQ test
Rtt_VNR = 0.607  # test-retest reliability of the UK Biobank verbal-numerical reasoning test

h2_VNR = 0.19
h2_IQ = h2_VNR * Rtt_IQ / Rtt_VNR  # heritability is a variance ratio, so it scales with reliability directly

# Real IQ GWAS effects are in SDs of the verbal-numerical reasoning score; converting per-SD effects
# between measures scales by the ratio of SDs, i.e. the square root of the reliability ratio.
# Population GWAS effects also include indirect effects (e.g. genetic nurture), so they are scaled
# down to direct effects, which are what editing changes.
direct_effects_attenuation = 0.824
real_data_effect_scale = np.sqrt(Rtt_IQ / Rtt_VNR) * direct_effects_attenuation

h2_additive_IQ = 0.7
R_mate_IQ = 0.4
assortative_mating_correction_factor = np.sqrt(1 - h2_additive_IQ * R_mate_IQ)
IQ_effect_scale = 15 * assortative_mating_correction_factor  # IQ points per SD, corrected for assortative mating

current_predictor_R = 0.222             # embryo selection with public data: EA4 (Okbay et al. 2022) cognitive performance PGI

h2_lifespan = 0.1
lifespan_effect_scale = 10  # years per SD of lifespan


# Global variables to be used by worker processes, inherited via fork (see get_multiple_results)
patterns_df = None
pattern_ld_mtxs_dict = None


# Safety factor applied to the measured peak private memory of a simulation when sizing the pool.
SIM_MEMORY_SAFETY = float(os.environ.get('SIM_MEMORY_SAFETY', 1.5))


@util.cache_ignore
def get_default_num_processes(worker_memory_gb=None):
    """
    Number of simulation worker processes: a quarter of the CPUs, so each worker gets a few
    BLAS threads (see threadpool_limits in get_multiple_results), reduced so that each worker
    has worker_memory_gb of the memory currently available. Only affects speed, not results.
    """
    by_cpu = max(1, util.get_cpu_count() // 4)
    if worker_memory_gb is None:
        return by_cpu
    by_memory = int(util.get_available_memory_gb() // (worker_memory_gb * SIM_MEMORY_SAFETY))
    return max(1, min(by_cpu, by_memory))


@util.cache_ignore
def get_peak_private_memory_gb():
    """
    Lower bound on this process's peak private memory: peak RSS minus the pages currently
    shared with the parent (the fork-inherited pattern LD matrices, which are all touched early).
    """
    try:
        with open('/proc/self/status') as f:
            hwm_kb = next(int(l.split()[1]) for l in f if l.startswith('VmHWM:'))
        with open('/proc/self/smaps_rollup') as f:
            shared_kb = sum(int(l.split()[1]) for l in f if l.startswith(('Shared_Clean:', 'Shared_Dirty:')))
        return max(0, hwm_kb - shared_kb) / 2**20
    except (OSError, StopIteration):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def run_and_measure(get_results_fn, args):
    """Run one simulation in a worker and report its peak private memory alongside the result."""
    result = get_results_fn(*args)
    return result, get_peak_private_memory_gb()


def get_clumps(pops, effect_std, num_clumps, causal_snps_per_clump, ld_cutoff, seed, effect_size=None):
    """
    Generate clumps based on patterns using the shared patterns data.
    
    Args:
        pops: List of populations
        effect_std: Standard deviation of effects
        num_clumps: Number of clumps to generate
        causal_snps_per_clump: Number of causal SNPs per clump
        ld_cutoff: LD cutoff value
        seed: Random seed
        effect_size: Optional fixed effect size
        
    Returns:
        Tuple of (clumps_df, clump_ld_mtxs_dict)
    """
    np.random.seed(seed)
    
    # Use the global patterns data set by the worker initializer
    global patterns_df, pattern_ld_mtxs_dict

    clumps_df, clump_ld_mtxs_dict = sim.get_clumps(
        patterns_df, pattern_ld_mtxs_dict, num_clumps, 
        causal_snps_per_clump, ld_cutoff, effect_std, effect_size
    )

    for pop in pops:
        print(f"h^2_{pop} = {sim.get_h2(clumps_df, pop)}")

    return clumps_df, clump_ld_mtxs_dict


def get_multiple_results(get_results_fn, pops, specific_args, has_data_fraction, num_clumps, 
                         causal_snps_per_clump, ld_cutoff, k_max, snp_heritability, seed, 
                         num_results, num_processes=None, num_patterns=100, pattern_radius=500000, 
                         causal_candidate_radius=300000, maf_cutoff=.01):
    """
    Get multiple simulation results using shared patterns data across processes.
    
    Args:
        get_results_fn: Function to get results
        pops: List of populations
        specific_args: Additional arguments for get_results_fn
        has_data_fraction: Fraction of SNPs with data
        num_clumps: Number of clumps to generate
        causal_snps_per_clump: Number of causal SNPs per clump
        ld_cutoff: LD cutoff value
        k_max: Maximum number of causal variants
        snp_heritability: Heritability of trait
        seed: Random seed
        num_results: Number of results to generate
        num_processes: Number of processes to use
        num_patterns: Number of patterns to generate
        pattern_radius: Radius around SNPs to include in pattern
        causal_candidate_radius: Radius for causal candidates
        maf_cutoff: Minor allele frequency cutoff
        
    Returns:
        List of results dataframes
    """
    # Get index DataFrame
    idx_df = util.get_cached(sim.get_multipop_idx_df)(pops, maf_cutoff)

    # Calculate effect size
    num_causal_snps = num_clumps * causal_snps_per_clump
    allele_variance = sim.get_allele_variance(idx_df, pops)
    effect_variance = snp_heritability / (allele_variance * num_causal_snps)
    effect_std = np.sqrt(effect_variance)

    # Generate patterns
    global patterns_df, pattern_ld_mtxs_dict
    patterns_df, pattern_ld_mtxs_dict = sim.get_patterns(
        idx_df, num_patterns, pattern_radius, causal_candidate_radius
    )
    del idx_df

    # Generate random seeds
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**32, size=num_results).tolist()

    # Prepare arguments for parallel processing
    args_list = [
        (pops,) + specific_args + (
            has_data_fraction, num_clumps, causal_snps_per_clump, 
            ld_cutoff, k_max, effect_std, seeds[i]
        ) for i in range(num_results)
    ]

    # Share patterns data across processes with fork's copy-on-write. The fork context is
    # requested explicitly: with spawn/forkserver (the default on macOS and on Python >= 3.14)
    # the workers would not inherit the globals set above, and the LD matrices are far too
    # large to pickle to each worker.
    #
    # A simulation's private memory (its clumps, sumstats and finemapping state) depends on the
    # parameters and can reach tens of GB, so unless num_processes is given the first simulation
    # runs alone and its measured peak sizes the pool for the rest.
    ctx = multiprocessing.get_context('fork')
    cpu_count = util.get_cpu_count()
    results_dfs_list = []

    if num_processes is None:
        with threadpool_limits(limits=cpu_count):
            with ctx.Pool(1) as pool:
                (first_result, worker_memory_gb), = pool.starmap(run_and_measure, [(get_results_fn, args_list[0])])
        results_dfs_list.append(first_result)
        args_list = args_list[1:]
        num_processes = get_default_num_processes(worker_memory_gb)
        print(f"first simulation used {worker_memory_gb:.1f} GB; {util.get_available_memory_gb():.0f} GB available")

    if args_list:
        num_threads = max(1, cpu_count // num_processes)
        print(f"simulation pool: {num_processes} processes x {num_threads} threads")
        with threadpool_limits(limits=num_threads):
            with ctx.Pool(num_processes) as pool:
                results_dfs_list += pool.starmap(get_results_fn, args_list, chunksize=1)

    return results_dfs_list


def get_scaling_results(pops, num_samples_list, has_data_fraction, num_clumps, causal_snps_per_clump, ld_cutoff, k_max, effect_std, seed):
    clump_dfs, clump_ld_mtxs_dict = get_clumps(pops, effect_std, num_clumps, causal_snps_per_clump, ld_cutoff, seed)
    gwases = sim.simulate_data_scaling(clump_dfs, clump_ld_mtxs_dict, num_samples_list, has_data_fraction)
    results_dfs = sim.finemap_gwases(gwases, effect_std, causal_snps_per_clump, k_max)
    return results_dfs


def get_multipop_results(pops, base_pop, base_num_samples, num_samples, has_data_fraction, num_clumps, causal_snps_per_clump, ld_cutoff, k_max, effect_std, seed):
    clump_dfs, clump_ld_mtxs_dict = get_clumps(pops, effect_std, num_clumps, causal_snps_per_clump, ld_cutoff, seed)
    gwases = sim.get_multipop_gwases(clump_dfs, clump_ld_mtxs_dict, base_pop, base_num_samples, num_samples, has_data_fraction)
    results_dfs = sim.finemap_gwases(gwases, effect_std, causal_snps_per_clump, k_max)
    return results_dfs


def get_averaged_edit_dfs(edit_dfs, max_edits):
    effects_list = [edit_df['expected_effect'] for edit_df in edit_dfs]
    true_effects_list = [edit_df['true_effect'] for edit_df in edit_dfs]

    mean_expected_effects = pd.concat(effects_list, axis=1).mean(axis=1)
    mean_true_effects = pd.concat(true_effects_list, axis=1).mean(axis=1)

    averaged_edit_df = edit_dfs[0].copy()
    averaged_edit_df['expected_effect'] = mean_expected_effects
    averaged_edit_df['true_effect'] = mean_true_effects

    return averaged_edit_df


def get_combined_edit_dfs(results_dfs_list, max_edits, parental_alleles_only=False):
    combined_edit_dfs = []

    for step in range(len(results_dfs_list[0])):
        step_results_dfs = [results_dfs[step] for results_dfs in results_dfs_list]
        step_edit_dfs = [editing.get_editing_power(results_df, max_edits, parental_alleles_only=parental_alleles_only, interpolate=True) for results_df in step_results_dfs]
        combined_edit_df = get_averaged_edit_dfs(step_edit_dfs, max_edits)
        combined_edit_dfs.append(combined_edit_df)

    return combined_edit_dfs


def make_multicurve_editing_plot(edit_dfs, curve_labels, title, edits_label, effects_label, effect_scale, num_edits_to_plot):
    plots.plot_editing_power_multiple_curves(edit_dfs, curve_labels, num_edits_to_plot=num_edits_to_plot, effect_scale=effect_scale, plot_title=title, effects_label=effects_label, edits_label=edits_label, plot_true_effects=False)


def make_multipop_plot(num_processes=None):
    """
    Generate plot showing IQ gain from multiple populations.
    
    Args:
        num_processes: Optional number of processes to use for parallel computation
    """
    pops = ['AFR', 'AMR', 'CSA', 'EAS', 'EUR', 'MID']
    base_pop = 'EUR'
    base_num_samples = 125e3
    num_samples = 125e3
    has_data_fraction = 1
    snp_heritability = h2_IQ
    num_clumps = 20000
    causal_snps_per_clump = 1
    ld_cutoff = 0.7
    k_max = 1
    seed = 42
    num_sims = 4

    results_dfs_list = util.get_cached(get_multiple_results, ignore_args=["num_processes"])(get_multipop_results, pops, (base_pop, base_num_samples, num_samples), has_data_fraction, num_clumps, causal_snps_per_clump, ld_cutoff, k_max, snp_heritability, seed, num_sims, num_processes)

    max_edits = 1000
    edit_dfs = get_combined_edit_dfs(results_dfs_list, max_edits)

    curve_labels = [f"{round(base_num_samples / 1000)}k EUR + {round(num_samples / 1000)}k {pop}" for pop in pops]
    plots.plot_editing_power_multiple_curves(edit_dfs, curve_labels, num_edits_to_plot=[100, 300, 500, max_edits], plot_true_effects=False, effect_scale=IQ_effect_scale, plot_title="Simulated scaling of IQ gain with data from multiple ancestries", effects_label="IQ gain", title_fontsize=16)


def make_causal_snp_prob_plots(results_dfs, num_snps, num_clumps):
    high_df = results_dfs[-1].copy()
    high_df['mean_abs'] = high_df['mean'].abs()
    high_df = high_df.sort_values(by='mean_abs', ascending=False)

    clump_count = 0

    for clump_idx, clump_df in high_df.groupby('clump_idx', sort=False):
        if len(clump_df) >= num_snps and clump_count < num_clumps:
            if (clump_df.sort_values(by='prob', ascending=False).iloc[0:num_snps]['true_effect'] != 0).sum() > 0:
                low_clump_df = results_dfs[0][results_dfs[0]['clump_idx'] == clump_idx]
                if low_clump_df['prob'].max() < 0.2 and low_clump_df['prob'].max() > 0.01:
                    clump_results_dfs = []

                    for results_df in results_dfs:
                        clump_results_df = results_df[results_df['clump_idx'] == clump_idx].copy()
                        if len(clump_results_df) > 0:
                            clump_results_dfs.append(clump_results_df)
                        else:
                            continue

                    if len(clump_results_dfs) < len(results_dfs):
                        continue

                    make_causal_snp_prob_plot(clump_results_dfs, num_snps)
                    clump_count += 1


def make_causal_snp_prob_plot(results_dfs, num_snps):
    os.makedirs("output_dir/p_causal", exist_ok=True)
    os.makedirs("working_dir/plots/p_causal", exist_ok=True)

    high_df = results_dfs[-1].sort_values(by='prob', ascending=False).iloc[0:num_snps].sort_values(by='idx').set_index('idx', drop=False)
    plot_filepaths = []

    for df in results_dfs:
        df = df.sort_values(by='idx').set_index('idx', drop=False)
        df = df.loc[high_df.index]

        colors = ['red' if df.iloc[i]['true_effect'] != 0 else 'blue' for i in range(len(df))]

        plt.bar([str(i) for i in range(len(df))], df['prob'], color=colors)

        num_samples_str = f"{round(df.iloc[0]['N_eff'] / 1000)}k"
        plt.title(f"p(causal | samples = {num_samples_str})")
        plt.xlabel('variant')
        plt.ylabel('p(causal)')
        plt.ylim(0, 1)

        plot_filepath = f"working_dir/plots/p_causal/p_causal_{num_samples_str}.png"
        plt.savefig(plot_filepath, dpi=600)
        plt.close()

        plot_filepaths.append(plot_filepath)

    clump_idx = high_df.iloc[0]['clump_idx']
    gif_filename = f"output_dir/p_causal/p_causal_{clump_idx}.gif"
    imageio.mimsave(gif_filename, [imageio.imread(f) for f in plot_filepaths], fps=1, loop=0)


def make_disease_risk_plot_A():
    disease_list = ["alzheimer", "breast_cancer", "ckd", "colon_cancer", "osteoarthritis"]
    disease_labels = ["Alzheimer's", "Breast Cancer", "Chronic Kidney Disease", "Colon Cancer", "Osteoarthritis"]
    edit_dfs = []
    max_edits = 100
    plot_title = "Reduction of disease risk with gene editing"
    effects_label = "risk reduction"
    thresholds = [None] * len(disease_list)

    for disease in disease_list:
        results_df = util.get_cached(finemap_trait.get_results)(disease, 1e-6, .01, .1, .3, k_max=1)
        edit_df = editing.get_editing_power(results_df, max_edits, decrease=True, interpolate=True)
        edit_dfs.append(edit_df)

    plots.plot_editing_power_multiple_curves(edit_dfs, disease_labels, num_edits_to_plot=[10, 30, 50, 100], risk_plot=True, thresholds=thresholds, plot_title=plot_title, effects_label=effects_label, output_name=plot_title + ' (A)')


def make_disease_risk_plot_B():
    disease_list = ["cad", "depression", "parkinson", "stroke", "t2d"]
    disease_labels = ["Coronary Artery Disease", "Depression", "Parkinson's", "Stroke", "Type 2 Diabetes"]
    edit_dfs = []
    max_edits = 100
    plot_title = "Reduction of disease risk with gene editing"
    effects_label = "risk reduction"
    thresholds = [None] * len(disease_list)
    thresholds[1] = stats.norm.ppf(1 - 0.083)

    for disease in disease_list:
        results_df = util.get_cached(finemap_trait.get_results)(disease, 1e-6, .01, .1, .3, k_max=1)
        edit_df = editing.get_editing_power(results_df, max_edits, decrease=True, interpolate=True)
        edit_dfs.append(edit_df)

    plots.plot_editing_power_multiple_curves(edit_dfs, disease_labels, num_edits_to_plot=[10, 30, 50, 100], risk_plot=True, thresholds=thresholds, plot_title=plot_title, effects_label=effects_label, output_name=plot_title + ' (B)')


def get_sim_scaling_results(pop, num_samples_list, has_data_fraction, num_clumps, causal_snps_per_clump,
                            ld_cutoff, k_max, snp_heritability, seed, num_sims, num_processes=None):
    """
    Simulate GWASes of increasing sample size and finemap them, num_sims times.

    Returns:
        List (one per simulation) of lists (one per sample size) of finemapping results dataframes
    """
    return util.get_cached(get_multiple_results, ignore_args=["num_processes"])(
        get_scaling_results, [pop], (num_samples_list,), has_data_fraction,
        num_clumps, causal_snps_per_clump, ld_cutoff, k_max,
        snp_heritability, seed, num_sims, num_processes
    )


def get_real_edit_df(trait_name, max_edits, parental_alleles_only, effect_scale):
    real_results_df = util.get_cached(finemap_trait.get_results)(trait_name, 1e-6, .01, .1, .3)

    real_edit_df = editing.get_editing_power(real_results_df, max_edits, parental_alleles_only=parental_alleles_only, interpolate=True)
    real_edit_df['expected_effect'] *= effect_scale

    return real_edit_df


def get_embryo_selection_dfs(predictor_R_list, max_edits):
    es_dfs = []
    for predictor_R in predictor_R_list:
        es_df = pd.DataFrame()
        es_df['num_edits'] = np.linspace(1, max_edits, max_edits)
        es_df['expected_effect'] = stats.norm.ppf(0.5 ** (1 / es_df['num_edits']), loc=0, scale=predictor_R/np.sqrt(2))
        es_dfs.append(es_df)
    return es_dfs


def make_IQ_scaling_plot(parental_alleles_only=False, num_processes=None):
    """
    Generate plot showing IQ gain scaling with simulated GWAS sample size.

    Args:
        parental_alleles_only: Whether to only edit variants where at least one parent carries the target allele
        num_processes: Optional number of processes to use for parallel computation
    """
    pop = 'EUR'
    num_samples_list = [125e3, 250e3, 500e3, 1e6]
    has_data_fraction = 1
    snp_heritability = h2_IQ
    num_clumps = 20000
    causal_snps_per_clump = 1
    ld_cutoff = 0.7
    k_max = 1
    seed = 43
    num_sims = 4

    plot_title = "Simulated scaling of IQ gain with data samples"
    edits_label = "number of edits"
    effects_label = "IQ gain"
    num_edits_to_plot = [100, 300, 500, 1000]
    max_edits = num_edits_to_plot[-1]

    results_dfs_list = get_sim_scaling_results(pop, num_samples_list, has_data_fraction, num_clumps, causal_snps_per_clump, ld_cutoff, k_max, snp_heritability, seed, num_sims, num_processes)

    edit_dfs = get_combined_edit_dfs(results_dfs_list, max_edits, parental_alleles_only=parental_alleles_only)

    curve_labels = [f"samples = {round(num_samples / 1000)}k" for num_samples in num_samples_list]
    if parental_alleles_only:
        plot_title += " (parental alleles only)"
    make_multicurve_editing_plot(edit_dfs, curve_labels, plot_title, edits_label, effects_label, IQ_effect_scale, num_edits_to_plot)


def make_lifespan_scaling_plot(num_processes=None):
    """
    Generate plot showing lifespan gain scaling with simulated GWAS sample size.

    Args:
        num_processes: Optional number of processes to use for parallel computation
    """
    pop = 'EUR'
    num_samples_list = [500e3, 1e6, 2e6, 4e6]
    has_data_fraction = 1
    snp_heritability = h2_lifespan
    num_clumps = 20000
    causal_snps_per_clump = 1
    ld_cutoff = 0.7
    k_max = 1
    seed = 42
    num_sims = 4

    plot_title = "Simulated scaling of lifespan gain with data samples"
    edits_label = "number of edits"
    effects_label = "years gained"
    num_edits_to_plot = [100, 300, 500, 1000]
    max_edits = num_edits_to_plot[-1]

    results_dfs_list = get_sim_scaling_results(pop, num_samples_list, has_data_fraction, num_clumps, causal_snps_per_clump, ld_cutoff, k_max, snp_heritability, seed, num_sims, num_processes)

    edit_dfs = get_combined_edit_dfs(results_dfs_list, max_edits)

    curve_labels = [f"samples = {round(num_samples / 1000)}k" for num_samples in num_samples_list]
    make_multicurve_editing_plot(edit_dfs, curve_labels, plot_title, edits_label, effects_label, lifespan_effect_scale, num_edits_to_plot)


def make_IQ_editing_vs_ES_plot(parental_alleles_only=False):
    """
    Generate plot comparing IQ gain from editing vs embryo selection using public datasets.

    Args:
        parental_alleles_only: Whether to only edit variants where at least one parent carries the target allele
    """
    gwas_trait_name = "IQ"
    plot_title = "Effects of editing and embryo selection on IQ with public datasets"
    num_edits_to_plot = [100, 300, 500, 1000]
    max_edits = num_edits_to_plot[-1]

    edit_dfs = [get_real_edit_df(gwas_trait_name, max_edits, parental_alleles_only, real_data_effect_scale)]
    edit_dfs += get_embryo_selection_dfs([current_predictor_R], max_edits)

    curve_labels = ["editing", "embryo selection"]
    if parental_alleles_only:
        plot_title += " (parental alleles only)"
    plots.plot_editing_power_multiple_curves(edit_dfs, curve_labels, num_edits_to_plot=num_edits_to_plot, plot_true_effects=False, effect_scale=IQ_effect_scale, plot_title=plot_title, effects_label="IQ gain", edits_label="number of edits / number of embryos", title_fontsize=14)


if __name__ == "__main__":
    # num_processes=None: each simulation pool is sized when it starts (get_default_num_processes)
    make_IQ_scaling_plot()
    make_IQ_scaling_plot(parental_alleles_only=True)
    make_lifespan_scaling_plot()
    make_IQ_editing_vs_ES_plot()
    make_IQ_editing_vs_ES_plot(parental_alleles_only=True)
    make_disease_risk_plot_A()
    make_disease_risk_plot_B()
