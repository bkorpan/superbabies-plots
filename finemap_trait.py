import gwas
import util
import finemap_gwas


def get_results(trait_name, p_value_cutoff, maf_cutoff, clumping_ld_cutoff, linking_ld_cutoff, k_max=10, excluded_ranges=[]):
    ss_df, gwas_info = util.get_cached(gwas.get_gwas)(trait_name)
    results_df = finemap_gwas.finemap_gwas(ss_df, gwas_info, p_value_cutoff, maf_cutoff, clumping_ld_cutoff, linking_ld_cutoff, k_max, excluded_ranges)
    return results_df
