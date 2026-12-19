import numpy as np
from numpy import pi, log, identity
from numpy.linalg import det, inv
import pandas as pd

import util


def get_results_df(ss_df, configs_df, destandardize_effects):
    # Explode the 'idxs' column to flatten the indices
    exploded_df = configs_df.explode(['idxs', 'b_mean'])
    exploded_df = exploded_df.iloc[1:]

    # Calculate 'mean_prob' as the product of 'b_mean' and 'prob'
    exploded_df['mean'] = exploded_df['b_mean'] * exploded_df['prob']

    # Group by 'idxs' and sum the 'prob' and 'mean_prob' columns
    agg_df = exploded_df.groupby('idxs').agg({
        'prob': 'sum',
        'mean': 'sum'
    })

    agg_df = agg_df.sort_index()

    results_df = ss_df.copy()
    results_df['prob'] = agg_df['prob']
    results_df['mean'] = agg_df['mean']

    if destandardize_effects:
        results_df['mean'] /= np.sqrt(2 * results_df['af'] * (1 - results_df['af']))

    return results_df


def finemap_clump(ss_df, ld_mtx, prior=None, prior_k_expected=1, prior_null=.99, sigma_e=1, sigma_b=.05, a1=1, a2=1, a3=1, k_max=100, max_iterations=100000, max_configs=10000000, num_convergence_iterations=100, convergence_threshold=1e-3, config_max_ld=1, use_standardized_effects=False, check_positive_definite=True, debug_output=False, seed=None, suppress_output=False):
    np.random.seed(seed)
    num_snps = len(ss_df)
    assert num_snps > 0
    assert ss_df['idx'].is_monotonic_increasing

    if prior is None:
        if prior_k_expected < num_snps:
            prior = np.ones(num_snps) * prior_k_expected / num_snps
        else:
            prior = np.ones(num_snps) * (num_snps - 1) / num_snps

    def sss():
        if 'has_data' in ss_df.columns:
            u = np.array(ss_df['has_data'])
        else:
            u = np.ones(num_snps, dtype=bool)

        n = np.array(ss_df['N_eff'])

        if use_standardized_effects:
            z = np.array(ss_df['z_score'])[u]
            N = util.get_n_mtx(n)

            G = ld_mtx * N
            w = z * n[u]**(1/2)
        else:
            af = np.array(ss_df['af'])
            beta = np.array(ss_df['beta'])[u]

            G = util.get_gram_mtx(ld_mtx, af, n)
            w = beta * np.diag(G)[u]

        has_missing_snps = not u.all()

        if has_missing_snps:
            G_uu = G[u][:,u]
            G_us = G[u]
            G_uu_inv = inv(G_uu)

            G = G_us.T @ (G_uu_inv @ G_us)
            w = G_us.T @ (G_uu_inv @ w)

        num_evals = 0

        def get_add_cfgs_idxs(config_idxs):
            if len(config_idxs) < k_max:
                # Convert config_idxs to a set for faster lookup
                cfg_idxs_set = set(config_idxs)
                # Compute remaining indices by subtracting the current indices from the full range
                remaining_idxs = set(range(num_snps)) - cfg_idxs_set
                # Generate new configurations by adding each remaining index
                add_cfgs_idxs = [tuple(sorted(config_idxs + (i,))) for i in remaining_idxs]
                return add_cfgs_idxs
            return []

        def get_sub_cfgs_idxs(config_idxs):
            if len(config_idxs) > 0:
                cfg_idxs_set = set(config_idxs)
                remaining_idxs = sorted(set(range(num_snps)) - cfg_idxs_set)
                # Generate new configurations by swapping out each index
                sub_cfgs_idxs = [
                    tuple(sorted((cfg_idxs_set - {j}) | {i}))
                    for i in remaining_idxs
                    for j in config_idxs
                ]
                return sub_cfgs_idxs
            return []

        def get_del_cfgs_idxs(config_idxs):
            if len(config_idxs) > 1:
                return [config_idxs[:i] + config_idxs[i+1:] for i in range(len(config_idxs))]
            return []

        def evaluate_configs(configs_idxs, configs):
            evals = {}
            new_evals = {}
            # Convert configs_idxs to numpy array
            if len(configs_idxs) > 0:
                configs_idxs_arr = np.array(configs_idxs)  # shape (num_configs, k)
                in_configs_mask = np.array([key in configs for key in configs_idxs])
                process_mask = ~in_configs_mask
                num_configs_to_process = np.sum(process_mask)
                nonlocal num_evals
                num_evals += len(configs_idxs)

                if num_configs_to_process > 0:
                    # Process configurations
                    configs_to_process_idxs = configs_idxs_arr[process_mask]  # shape (num_to_process, k)
                    num_to_process = configs_to_process_idxs.shape[0]
                    k = configs_to_process_idxs.shape[1]

                    # Create indices for advanced indexing
                    idx_row = configs_to_process_idxs[:, :, None]  # shape (num_to_process, k, 1)
                    idx_col = configs_to_process_idxs[:, None, :]  # shape (num_to_process, 1, k)

                    # Extract G_cfgs using advanced indexing
                    G_cfgs = G[idx_row, idx_col]           # shape (num_to_process, k, k)
                    w_cfgs = w[configs_to_process_idxs]    # shape (num_to_process, k)

                    skip_config = np.zeros(num_to_process, dtype=bool)

                    if config_max_ld < 1:
                        R_matrices = ld_mtx[idx_row, idx_col]  # shape (num_to_process, k, k)
                        identity_k = np.eye(k)
                        abs_diff = np.abs(R_matrices - identity_k[None, :, :])  # shape (num_to_process, k, k)
                        max_abs_diff = np.max(abs_diff.reshape(num_to_process, -1), axis=1)
                        too_high_ld = max_abs_diff > config_max_ld
                        skip_config |= too_high_ld

                    if check_positive_definite:
                        # Compute eigenvalues
                        eigvals = np.linalg.eigvalsh(G_cfgs)  # shape (num_matrices, k)
                        # Check if all eigenvalues are greater than tol
                        tol = 1e-8
                        all_positive = np.all(eigvals > tol, axis=1)  # shape (num_matrices,)
                        # Update skip_config
                        skip_config |= ~all_positive

                    ranks = np.linalg.matrix_rank(G_cfgs)
                    is_singular = ranks < k
                    skip_config |= is_singular

                    valid_indices = np.nonzero(~skip_config)[0]
                    if len(valid_indices) > 0:
                        # Proceed to compute evaluations
                        w_cfgs_valid = w_cfgs[valid_indices]       # shape (num_valid, k)
                        G_cfgs_valid = G_cfgs[valid_indices]       # shape (num_valid, k, k)
                        num_valid = len(valid_indices)
                        # Compute b_hat
                        b_hat = np.linalg.solve(G_cfgs_valid, w_cfgs_valid[:, :, None])[:, :, 0]  # shape (num_valid, k)
                        s = sigma_b / sigma_e
                        # Compute get_log_bf_and_b_mean inline
                        identity_k = np.eye(k)
                        A_array = identity_k[None, :, :] + s**2 * G_cfgs_valid  # shape (num_valid, k, k)
                        A_inv_array = np.linalg.inv(A_array)  # shape (num_valid, k, k)
                        S_array = (identity_k[None, :, :] - A_inv_array) @ G_cfgs_valid / sigma_e**2  # shape (num_valid, k, k)
                        # Compute b_hat.T @ S @ b_hat
                        b_hat_S = np.einsum('bi,bij->bj', b_hat, S_array)  # shape (num_valid, k)
                        b_hat_S_b_hat = np.einsum('bi,bi->b', b_hat_S, b_hat)  # shape (num_valid,)
                        log_det_A = np.log(np.linalg.det(A_array))  # shape (num_valid,)
                        log_bf = 0.5 * (b_hat_S_b_hat - log_det_A)
                        b_mean = s**2 * np.einsum('bij,bjk,bk->bi', A_inv_array, G_cfgs_valid, b_hat)  # shape (num_valid, k)
                        # Compute log_prior
                        # Precompute log(prior) and log(1 - prior)
                        log_prior = np.zeros(num_valid)
                        if num_snps > 1:
                            null_cfg_prior = np.sum(log(1 - prior))
                            for i, cfg in enumerate(configs_to_process_idxs[valid_indices]):
                                snp_priors = prior[np.ix_(cfg)]
                                log_prior[i] = null_cfg_prior + np.sum(log(snp_priors) - log(1 - snp_priors))
                j = 0
                k = 0
                for i in range(len(configs_idxs)):
                    key = configs_idxs[i]
                    if in_configs_mask[i]:
                        evals[key] = configs[key]
                    else:
                        if not skip_config[j]:
                            evals[key] = (log_bf[k], log_prior[k], b_mean[k], b_hat[k])
                            new_evals[key] = (log_bf[k], log_prior[k], b_mean[k], b_hat[k])
                            k += 1
                        j += 1
            return evals, new_evals


        def select_config(config_cats):
            def sample_config(configs, a):
                if len(configs) > 0:
                    log_bf = np.array([x[0] for x in configs.values()])
                    log_prior = np.array([x[1] for x in configs.values()])
                    log_score = (log_prior + log_bf) * a
                    probs = util.softmax(log_score)
                    config_idx = np.random.choice(len(configs), p=probs)
                    return (list(configs.keys())[config_idx], list(configs.values())[config_idx])
                else:
                    return None

            sampled_cat_configs = [sample_config(cat, a1) for cat in config_cats]
            sampled_cat_configs = {x[0]: x[1] for x in sampled_cat_configs if x is not None}
            selected_config = sample_config(sampled_cat_configs, a2)

            return selected_config[0]

        def sss_iteration(config_idxs, configs):
            add_cfgs_idxs = get_add_cfgs_idxs(config_idxs)
            add_configs, new_add_configs = evaluate_configs(add_cfgs_idxs, configs)

            del_cfgs_idxs = get_del_cfgs_idxs(config_idxs)
            del_configs, new_del_configs = evaluate_configs(del_cfgs_idxs, configs)

            sub_cfgs_idxs = get_sub_cfgs_idxs(config_idxs)
            sub_configs, new_sub_configs = evaluate_configs(sub_cfgs_idxs, configs)

            next_config = select_config([add_configs, sub_configs, del_configs])
            new_configs = new_add_configs | new_sub_configs | new_del_configs

            return next_config, new_configs

        def update_convergence_count(old_count, old_post, old_max_logit, new_configs):
            if len(new_configs) > 0:
                new_config_logits = np.array([x[0] + x[1] for x in new_configs.values()])
                new_max_logit = max(np.max(new_config_logits), old_max_logit)
                old_post *= np.exp(old_max_logit - new_max_logit)
                new_post = np.sum(np.exp(new_config_logits - new_max_logit)) + old_post
                frac_new = 1 - old_post / new_post
            else:
                new_max_logit = old_max_logit
                new_post = old_post
                frac_new = 0

            if frac_new < convergence_threshold:
                new_count = old_count + 1
            else:
                new_count = 0

            return new_count, new_post, new_max_logit

        # Initialize with null configuration
        configs = {(): (0, log(prior_null / (1 - prior_null)), np.array([]), np.array([]))}
        config_idxs = ()

        convergence_count = 0
        post_sum = prior_null / (1 - prior_null)
        max_logit = log(prior_null / (1 - prior_null))

        for iteration in range(max_iterations):
            if debug_output:
                print(f"iteration {iteration}: k = {len(config_idxs)}, num_configs = {len(configs)}")
                print(f"config = {config_idxs}")
                config_log10bf = configs[config_idxs][0] / np.log(10)
                print(f"config log10bf = {config_log10bf}")
                R = ld_mtx[np.ix_(config_idxs, config_idxs)]
                print(f"config det(R) = {det(R)}")

            config_idxs, new_configs = sss_iteration(config_idxs, configs)
            convergence_count, post_sum, max_logit = update_convergence_count(convergence_count, post_sum, max_logit, new_configs)
            configs |= new_configs

            if convergence_count >= num_convergence_iterations or num_snps == 1 or len(configs) >= max_configs:
                if not suppress_output:
                    print(f"converged after {num_evals} configuration evals ({len(configs)} unique) in {iteration + 1} iterations")
                break

        configs_idxs = list(configs.keys())
        configs_data = list(configs.values())
        configs_df = pd.DataFrame()
        configs_df['idxs'] = configs_idxs
        configs_df['log_bf'] = [x[0] for x in configs_data]
        configs_df['log_prior'] = [x[1] for x in configs_data]
        configs_df['b_mean'] = [x[2] for x in configs_data]
        configs_df['prob'] = util.softmax(configs_df['log_bf'] + configs_df['log_prior'])

        return configs_df

    if not suppress_output:
        print(f"finemapping clump with {num_snps} SNPs")

    configs_df = sss()
    results_df = get_results_df(ss_df, configs_df, use_standardized_effects)

    configs_df['num_snps'] = configs_df['idxs'].apply(len)
    k_prob = np.array([configs_df[configs_df['num_snps'] == k]['prob'].sum() for k in range(k_max + 1)])

    return results_df, configs_df, k_prob
