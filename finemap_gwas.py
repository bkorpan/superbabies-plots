import os
import multiprocessing

import pandas as pd
pd.set_option('future.no_silent_downcasting', True)
import numpy as np
from threadpoolctl import threadpool_limits

import ukbb
import finemap_clump


def get_significant_snps(ss_df, p_value_cutoff, maf_cutoff):
    sig_snps_df = ss_df[(ss_df['p_value'] <= p_value_cutoff) & (.5 - (ss_df['af'] - .5).abs() >= maf_cutoff)].copy()
    return sig_snps_df.reset_index(drop=True)


def get_clump_dfs(ss_df, ld_mtx, ld_cutoff):
    num_snps = len(ss_df)

    clump_idxs_list = []
    snps_mask = np.ones(num_snps, dtype=bool)

    def get_linked_snps_mask(clump_mask):
        return np.max(np.abs(ld_mtx[clump_mask, :]), axis=0) > ld_cutoff

    while snps_mask.any():
        clump_mask = np.zeros(num_snps, dtype=bool)
        clump_mask[np.argmax(snps_mask)] = True
        linked_snps_mask = get_linked_snps_mask(clump_mask)

        while (linked_snps_mask & ~clump_mask).any():
            clump_mask |= linked_snps_mask
            linked_snps_mask = get_linked_snps_mask(clump_mask)

        snps_mask &= ~clump_mask
        clump_idxs = np.nonzero(clump_mask)[0]
        clump_idxs_list.append(clump_idxs)

    clump_dfs = []

    for clump_idxs in clump_idxs_list:
        clump_df = ss_df.iloc[clump_idxs]
        clump_dfs.append(clump_df)

    return clump_dfs


def get_linked_clump_dfs(ss_df, idx_df, clump_dfs, linking_ld_cutoff, population, exclude_missing_snps, N_eff_tolerance=.1, minimum_coverage=.25, print_coverage=False):
    snp_df = pd.concat(clump_dfs)
    snp_df = snp_df.sort_values(by='idx').reset_index(drop=True)

    linked_clump_dfs = ukbb.get_linked_clump_dfs(clump_dfs, linking_ld_cutoff**2, population, max_processes=16)

    ss_df = ss_df.set_index('idx', drop=False).sort_index()
    ss_df['has_data'] = True

    joined_linked_clump_dfs = []
    clump_coverage_sum = 0

    for i, (clump_df, linked_clump_df) in enumerate(zip(clump_dfs, linked_clump_dfs)):
        linked_clump_df = linked_clump_df.join(ss_df, rsuffix='_drop')
        linked_clump_df['has_data'] = linked_clump_df['has_data'].fillna(False).astype(bool)

        if exclude_missing_snps:
            linked_clump_df = linked_clump_df[linked_clump_df['has_data']].copy()

        N_eff_median = linked_clump_df[linked_clump_df['has_data']]['N_eff'].median()
        linked_clump_df['has_data'] &= (linked_clump_df['N_eff'] < N_eff_median * (1 + N_eff_tolerance)) & (linked_clump_df['N_eff'] > N_eff_median / (1 + N_eff_tolerance))
        linked_clump_df.loc[~linked_clump_df['has_data'], 'N_eff'] = N_eff_median

        linked_clump_df = linked_clump_df[[col for col in linked_clump_df.columns if not col.endswith('_drop')]]
        linked_clump_df = linked_clump_df.reset_index(drop=True)
        linked_clump_df['clump_idx'] = i

        total_linked_snps = len(linked_clump_df)
        linked_snps_with_data = linked_clump_df['has_data'].sum()
        clump_coverage = linked_snps_with_data / total_linked_snps

        if clump_coverage >= minimum_coverage:
            joined_linked_clump_dfs.append(linked_clump_df)

        if print_coverage:
            print(f"clump {i} coverage = {clump_coverage * 100:.2f}%")
            clump_coverage_sum += clump_coverage

        assert set(clump_df['idx'].to_list()).issubset(set(linked_clump_df['idx'].to_list()))

    if print_coverage:
        average_coverage = clump_coverage_sum / len(clump_dfs)
        print(f"average coverage = {average_coverage * 100:.2f}%")

    return joined_linked_clump_dfs


def finemap_clump_wrapper(clump_df, clump_ld_mtx, prior_null, sigma_e, sigma_b, k_max):
    results_df, _, _ = finemap_clump.finemap_clump(clump_df, clump_ld_mtx, prior_null=prior_null, sigma_e=sigma_e, sigma_b=sigma_b, k_max=k_max, debug_output=False)
    return results_df


def star_wrapper(args):
    return finemap_clump_wrapper(*args)


def is_clump_excluded(clump_df, excluded_ranges):
    for excluded_range in excluded_ranges:
        chr_str, pos_range = excluded_range.split(':')
        start_pos, end_pos = pos_range.split('-')

        start_pos = int(start_pos)
        end_pos = int(end_pos)

        assert start_pos < end_pos

        if ((clump_df['chr'].astype(str) == chr_str) & (clump_df['pos'] >= start_pos) & (clump_df['pos'] < end_pos)).any():
            return True

    return False


def finemap_gwas(ss_df, gwas_info, p_value_cutoff, maf_cutoff, clumping_ld_cutoff, linking_ld_cutoff, k_max, excluded_ranges, dump_clumps=False, multiprocessed_finemapping=True, exclude_missing_snps=False):
    # Parameter validation
    assert clumping_ld_cutoff <= linking_ld_cutoff
    assert k_max > 0, "k_max must be positive"
    assert 'num_causal' in gwas_info, "gwas_info missing required field 'num_causal'"
    assert 'chip_heritability' in gwas_info, "gwas_info missing required field 'chip_heritability'"
    assert 'population' in gwas_info, "gwas_info missing required field 'population'"
    
    num_causal = gwas_info['num_causal']
    chip_heritability = gwas_info['chip_heritability']
    population = gwas_info['population']

    idx_df = ukbb.get_idx_df(population)
    num_snps = len(ss_df)
    print(f'num snps = {num_snps}')

    sig_snps_df = get_significant_snps(ss_df, p_value_cutoff, maf_cutoff)
    print(f'num significant snps = {len(sig_snps_df)}')
    print("Fetching LD matrix of significant SNPs")
    sig_snps_ld_mtx = ukbb.get_ld_mtx(sig_snps_df['idx'].to_list(), population)

    print("Clumping...")
    clump_dfs = get_clump_dfs(sig_snps_df, sig_snps_ld_mtx, clumping_ld_cutoff)
    print(f'num_clumps = {len(clump_dfs)}')

    print("Linking...")
    clump_dfs = get_linked_clump_dfs(ss_df, idx_df, clump_dfs, linking_ld_cutoff, population, exclude_missing_snps, print_coverage=True)

    print("Fetching clump LD matrices...")
    idxs_list = [clump_df['idx'].to_list() for clump_df in clump_dfs]
    clump_ld_mtxs = ukbb.get_ld_mtxs(idxs_list, population, max_processes=16)

    print("Starting finemapping...")

    def get_allele_variance(snp_df):
        af = np.array(snp_df[f'af'])
        allele_variance = np.sum(2 * af * (1 - af)) / len(af)
        return allele_variance

    if 'std' in gwas_info.index:
        pheno_std = gwas_info['std']
    else:
        pheno_std = 1

    allele_variance = get_allele_variance(idx_df)
    effect_variance = pheno_std**2 * chip_heritability / (allele_variance * num_causal)
    effect_std = np.sqrt(effect_variance)

    if 'phi' in gwas_info.index:
        phi = gwas_info['phi']
        effect_std /= np.sqrt(phi * (1 - phi))

    TOTAL_NUM_CLUMPS = 2e6
    prior_null = 1 - num_causal / TOTAL_NUM_CLUMPS

    results_dfs = []
    if dump_clumps:
        os.makedirs("working_dir/clumps", exist_ok=True)

    if multiprocessed_finemapping:
        args_list = []

        for clump_df, clump_ld_mtx in zip(clump_dfs, clump_ld_mtxs):
            sig_snp_mask = (clump_df['p_value'] <= p_value_cutoff)
            assert np.min(np.max(np.abs(clump_ld_mtx[sig_snp_mask]), axis=0)) > linking_ld_cutoff

            if not is_clump_excluded(clump_df, excluded_ranges):
                args_list.append((clump_df, clump_ld_mtx, prior_null, pheno_std, effect_std, k_max))

        results_dfs = []

        with threadpool_limits(limits=4):
            with multiprocessing.Pool(max(1, os.cpu_count() // 4)) as pool:
                for results_df in pool.imap(star_wrapper, args_list):
                    results_dfs.append(results_df)
    else:
        for i, (clump_df, clump_ld_mtx) in enumerate(zip(clump_dfs, clump_ld_mtxs)):
            if not is_clump_excluded(clump_df, excluded_ranges):
                if dump_clumps:
                    clump_df.to_csv(f"working_dir/clumps/clump_{i}_df.csv", index=False)
                    np.save(f"working_dir/clumps/clump_{i}_ld_mtx.npy", clump_ld_mtx)

                print(f"Finemapping clump {i+1}/{len(clump_dfs)}")
                results_df, _, _ = finemap_clump.finemap_clump(clump_df, clump_ld_mtx, prior_null=prior_null, sigma_e=pheno_std, sigma_b=effect_std, k_max=k_max, debug_output=False)
                results_dfs.append(results_df)

    results_df = pd.concat(results_dfs).sort_values(by='prob', ascending=False).reset_index(drop=True)

    return results_df
