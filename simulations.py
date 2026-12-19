import os
import sys
import multiprocessing
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.stats as stats

import ukbb
import util
import plots
import finemap_clump


def get_multipop_idx_df(pops, maf_cutoff):
    idx_df = pd.DataFrame()

    for pop in pops:
        pop_idx_df = ukbb.get_maf_filtered_idx_df(pop, maf_cutoff)
        if len(idx_df) > 0:
            pop_idx_df.drop(columns=['rsid', 'chr', 'pos', 'ref', 'alt'], inplace=True)
            idx_df = pd.merge(idx_df, pop_idx_df, how='inner', on='gfid', suffixes=('', f'_{pop}'))
        else:
            idx_df = pop_idx_df

    idx_df = idx_df.rename(columns={'af': f'af_{pops[0]}', 'idx': f'idx_{pops[0]}'})
    return idx_df


def generate_array_with_random_initial_one(shape, k):
    N = np.prod(shape)

    # If there's only one element:
    if N == 1:
        # If k>=1, that element must be 1; else 0
        return np.ones(shape, dtype=int) if k >= 1 else np.zeros(shape, dtype=int)

    # Create an empty array
    arr = np.zeros(shape, dtype=int)
    arr_flat = arr.ravel()

    # Choose a random index to place the guaranteed 1
    initial_one_index = np.random.randint(N)
    arr_flat[initial_one_index] = 1

    # Probability for the remaining elements
    p = (k - 1) / (N - 1)

    # Generate indices for all elements except the chosen one
    remaining_indices = np.setdiff1d(np.arange(N), [initial_one_index])

    # Fill the remaining indices with 1's based on probability p
    arr_flat[remaining_indices] = (np.random.rand(N - 1) < p).astype(int)

    return arr


@dataclass
class GWAS:
    ss_df: pd.DataFrame
    ld_mtxs: np.ndarray
    num_samples: float


def get_pops(snp_df):
    pops = [col[4:7] for col in snp_df.columns if 'idx_' in col]
    return pops


def get_patterns(idx_df, num_patterns, pattern_radius, causal_candidate_radius):
    pops = [col[4:7] for col in idx_df.columns if 'idx_' in col]
    assert len(pops) > 0

    num_snps = len(idx_df)
    snp_idx_spacing = num_snps // num_patterns

    pattern_dfs = []

    for pattern_idx in range(num_patterns):
        snp_idx = pattern_idx * snp_idx_spacing + snp_idx_spacing // 2
        snp = idx_df.iloc[snp_idx]
        pattern_df = idx_df[(idx_df['chr'] == snp['chr']) & ((idx_df['pos'] - snp['pos']).abs() < pattern_radius)].copy()

        pattern_df.reset_index(drop=True, inplace=True)
        pattern_df['pattern_idx'] = pattern_idx
        pattern_df['is_causal_candidate'] = (pattern_df['pos'] - snp['pos']).abs() < causal_candidate_radius

        pattern_dfs.append(pattern_df)

    patterns_df = pd.concat(pattern_dfs)

    pattern_ld_mtxs_dict = {}

    for pop in pops:
        print(f"Fetching {pop} LD matrices")
        idxs_list = [pattern_df[f'idx_{pop}'].to_list() for _, pattern_df in patterns_df.groupby('pattern_idx')]
        pattern_ld_mtxs = ukbb.get_ld_mtxs(idxs_list, pop, max_processes=8)
        pattern_ld_mtxs_dict[pop] = pattern_ld_mtxs

        pop_ld_score = sum(np.sum(ld_mtx ** 2) for ld_mtx in pattern_ld_mtxs)
        print(f"{pop} LD score = {pop_ld_score}")

    return patterns_df, pattern_ld_mtxs_dict


def get_clumps(patterns_df, pattern_ld_mtxs_dict, num_clumps, causal_snps_per_clump, ld_cutoff, effect_std, effect_size=None):
    pops = get_pops(patterns_df)
    num_patterns = len(patterns_df['pattern_idx'].unique())

    clump_dfs = []
    clump_ld_mtxs_dict = dict(zip(pattern_ld_mtxs_dict.keys(), [[] for i in range(len(pattern_ld_mtxs_dict))]))

    num_clumps_per_pattern = (num_clumps + num_patterns - 1) // num_patterns

    for pattern_idx in range(num_patterns):
        pattern_df = patterns_df[patterns_df['pattern_idx'] == pattern_idx].copy()
        multipop_pattern_ld_mtx = np.array([pattern_ld_mtxs_dict[pop][pattern_idx] for pop in pops])

        for clump_idx_offset in range(num_clumps_per_pattern):
            clump_idx = num_clumps_per_pattern * pattern_idx + clump_idx_offset
            if clump_idx >= num_clumps:
                break

            num_causal_candidates = pattern_df['is_causal_candidate'].sum()
            causal_snp_mask_candidates_only = generate_array_with_random_initial_one((num_causal_candidates,), causal_snps_per_clump)

            pattern_size = len(pattern_df)
            causal_snp_mask = np.zeros(pattern_size, dtype=bool)
            first_candidate_idx = pattern_df['is_causal_candidate'].idxmax()
            causal_snp_mask[first_candidate_idx : first_candidate_idx + num_causal_candidates] = causal_snp_mask_candidates_only

            snp_inclusion_mask = (np.max(np.abs(multipop_pattern_ld_mtx[:, causal_snp_mask]), axis=(0, 1)) > ld_cutoff)

            clump_df = pattern_df[snp_inclusion_mask].copy()
            causal_snp_mask = causal_snp_mask[snp_inclusion_mask]

            if effect_size is None:
                clump_df['true_effect'] = causal_snp_mask * np.random.normal(0, effect_std, len(clump_df))
            else:
                clump_df['true_effect'] = causal_snp_mask * effect_size

            clump_df.reset_index(drop=True, inplace=True)
            clump_df['clump_idx'] = clump_idx
            clump_dfs.append(clump_df)

            for i, pop in enumerate(pops):
                clump_ld_mtx = multipop_pattern_ld_mtx[i][snp_inclusion_mask][:, snp_inclusion_mask]
                clump_ld_mtxs_dict[pop].append(clump_ld_mtx)

    clumps_df = pd.concat(clump_dfs)

    return clumps_df, clump_ld_mtxs_dict


def get_pop_clumps_df(multipop_clumps_df, pop):
    pop_clumps_df = multipop_clumps_df.copy()

    pop_clumps_df = pop_clumps_df.rename(columns={f'af_{pop}': 'af', f'idx_{pop}': 'idx'})
    pop_clumps_df = pop_clumps_df[[col for col in pop_clumps_df.columns if not 'af_' in col and not 'idx_' in col]]

    return pop_clumps_df


def get_sumstats(clumps_df, ld_mtxs, num_samples, has_data_fraction):
    ss_df = clumps_df.copy()
    ss_df['has_data'] = True

    for clump_idx, clump_df in clumps_df.groupby('clump_idx'):
        clump_ld_mtx = ld_mtxs[clump_idx]

        true_effects = np.array(clump_df['true_effect'])
        af = np.array(clump_df['af'])
        true_effects_normed = true_effects * np.sqrt(2 * af * (1 - af))

        z_score_effect = num_samples**0.5 * (clump_ld_mtx @ true_effects_normed)
        z_score_noise = np.random.multivariate_normal(np.zeros(len(clump_df)), clump_ld_mtx)

        z_score = z_score_effect + z_score_noise
        se = 1 / np.sqrt(2 * num_samples * af * (1 - af))
        beta = z_score * se

        ss_df.loc[ss_df['clump_idx'] == clump_idx, 'z_score'] = z_score
        ss_df.loc[ss_df['clump_idx'] == clump_idx, 'beta'] = beta
        ss_df.loc[ss_df['clump_idx'] == clump_idx, 'se'] = se
        ss_df.loc[ss_df['clump_idx'] == clump_idx, 'N_eff'] = num_samples
        ss_df.loc[ss_df['clump_idx'] == clump_idx, 'has_data'] = util.random_boolean_array((len(clump_df),), has_data_fraction)

    return ss_df


def get_gwas(multipop_clumps_df, clump_ld_mtxs_dict, pop, num_samples, has_data_fraction=1):
    clumps_df = get_pop_clumps_df(multipop_clumps_df, pop)
    clump_ld_mtxs = clump_ld_mtxs_dict[pop]

    print(f"Generating {pop} sumstats")
    ss_df = get_sumstats(clumps_df, clump_ld_mtxs, num_samples, has_data_fraction)

    gwas = GWAS(ss_df, clump_ld_mtxs, num_samples)
    return gwas


def get_combined_gwas(gwases, skip_ld_mtxs=False):
    af_arr = np.array([np.array(gwas.ss_df['af']) for gwas in gwases])
    beta_arr = np.array([np.array(gwas.ss_df['beta']) for gwas in gwases])
    se_arr = np.array([np.array(gwas.ss_df['se']) for gwas in gwases])

    num_samples_arr = np.array([gwas.num_samples for gwas in gwases])
    num_samples = np.sum(num_samples_arr)

    af = np.einsum('k...,k->...', af_arr, num_samples_arr) / num_samples
    se = 1 / np.sqrt(2 * num_samples * af * (1 - af))
    beta = np.einsum('k...,k...->...', beta_arr, 1 / se_arr**2) * se**2
    z_score = beta / se

    if not skip_ld_mtxs:
        num_clumps = len(gwases[0].ld_mtxs)
        ld_mtxs = []

        for clump_idx in range(num_clumps):
            clump_start_iloc = np.argmax(np.array(gwases[0].ss_df['clump_idx'] == clump_idx))
            clump_size = gwases[0].ld_mtxs[clump_idx].shape[-1]

            ld_mtx_arr = np.array([gwas.ld_mtxs[clump_idx] for gwas in gwases])
            clump_se_arr = se_arr[:, clump_start_iloc : clump_start_iloc + clump_size]
            clump_se = se[clump_start_iloc : clump_start_iloc + clump_size]

            G_mtx = np.einsum('kij,ki,kj->ij', ld_mtx_arr, clump_se_arr**-1, clump_se_arr**-1)
            ld_mtx = G_mtx * np.outer(clump_se, clump_se)

            ld_mtxs.append(ld_mtx)

    ss_df = gwases[0].ss_df.copy()
    ss_df['af'] = af
    ss_df['beta'] = beta
    ss_df['se'] = se
    ss_df['z_score'] = z_score
    ss_df['N_eff'] = num_samples

    if skip_ld_mtxs:
        ld_mtxs = gwases[0].ld_mtxs

    combined_gwas = GWAS(ss_df, ld_mtxs, num_samples)

    return combined_gwas


def finemap_clump_wrapper(clump_df, clump_ld_mtx, prior_null, sigma_b, causal_snps_per_clump, k_max):
    clump_idx = clump_df.iloc[0]['clump_idx']
    print(f"finemapping clump {clump_idx}")
    results_df, _, _ = finemap_clump.finemap_clump(clump_df, clump_ld_mtx, prior_null=prior_null, sigma_b=sigma_b, prior_k_expected=causal_snps_per_clump, k_max=k_max, suppress_output=True, debug_output=False)
    return results_df


def get_finemapping_results(gwas, prior_null, effect_std, causal_snps_per_clump, p_value_cutoff, k_max, use_multiprocessing=True):
    z_score_cutoff = stats.norm.ppf(1 - p_value_cutoff / 2)

    if use_multiprocessing:
        args_list = []
        for clump_idx, clump_df in gwas.ss_df.groupby('clump_idx'):
            if clump_df[clump_df['has_data']]['z_score'].abs().max() >= z_score_cutoff:
                clump_ld_mtx = gwas.ld_mtxs[clump_idx]
                args_list.append((clump_df, clump_ld_mtx, prior_null, effect_std, causal_snps_per_clump, k_max))

        with multiprocessing.Pool(max(1, os.cpu_count() // 2)) as pool:
            results_dfs = pool.starmap(finemap_clump_wrapper, args_list, chunksize=1)
    else:
        results_dfs = []
        for clump_idx, clump_df in gwas.ss_df.groupby('clump_idx'):
            if clump_df[clump_df['has_data']]['z_score'].abs().max() >= z_score_cutoff:
                clump_ld_mtx = gwas.ld_mtxs[clump_idx]
                results_df, _, _ = finemap_clump.finemap_clump(clump_df, clump_ld_mtx, prior_null=prior_null, sigma_b=effect_std, prior_k_expected=causal_snps_per_clump, k_max=k_max, suppress_output=True)
                results_dfs.append(results_df)

    results_df = pd.concat(results_dfs)

    return results_df


def get_h2(snp_df, pop):
    """Calculate heritability from SNP effects and allele frequencies."""
    af = np.array(snp_df[f'af_{pop}'])
    beta = np.array(snp_df['true_effect'])
    h2 = np.sum(2 * af * (1 - af) * beta**2)
    return h2


def get_allele_variance(snp_df, pops):
    """Calculate allele variance across specified populations."""
    allele_variance = 0

    for pop in pops:
        af = np.array(snp_df[f'af_{pop}'])
        allele_variance += np.sum(2 * af * (1 - af)) / len(af)

    allele_variance /= len(pops)

    return allele_variance


def get_multipop_gwases(clumps_df, clump_ld_mtxs_dict, base_pop, base_num_samples, num_samples, has_data_fraction):
    """Create GWASes for multiple populations combined with a base population."""
    pops = get_pops(clumps_df)

    base_gwas = get_gwas(clumps_df, clump_ld_mtxs_dict, base_pop, base_num_samples, has_data_fraction)
    gwases = []

    for pop in pops:
        gwas = get_gwas(clumps_df, clump_ld_mtxs_dict, pop, num_samples, has_data_fraction)
        gwases.append(gwas)

    combined_gwases = []

    for gwas in gwases:
        combined_gwas = get_combined_gwas([base_gwas, gwas])
        combined_gwases.append(combined_gwas)

    return combined_gwases


def simulate_data_scaling(clumps_df, clump_ld_mtxs_dict, num_samples_list, has_data_fraction):
    """Simulate GWASes with increasing sample sizes."""
    pops = get_pops(clumps_df)
    assert len(pops) == 1
    pop = pops[0]

    gwases = []

    for i in range(len(num_samples_list)):
        if i == 0:
            num_samples = num_samples_list[0]
            gwas = get_gwas(clumps_df, clump_ld_mtxs_dict, pop, num_samples, has_data_fraction)
        else:
            num_samples = num_samples_list[i] - num_samples_list[i-1]
            tmp_gwas = get_gwas(clumps_df, clump_ld_mtxs_dict, pop, num_samples, has_data_fraction)
            gwas = get_combined_gwas([gwas, tmp_gwas], skip_ld_mtxs=True)
        gwases.append(gwas)

    return gwases


def finemap_gwases(gwases, effect_std, causal_snps_per_clump, k_max, p_value_cutoff=1e-6, prior_null=.99):
    """Run finemapping on multiple GWASes."""
    results_dfs = []

    for i, gwas in enumerate(gwases):
        print(f"finemapping GWAS {i+1} / {len(gwases)}")
        results_df = get_finemapping_results(gwas, prior_null, effect_std, causal_snps_per_clump, p_value_cutoff, k_max, use_multiprocessing=False)
        results_dfs.append(results_df)

    return results_dfs
