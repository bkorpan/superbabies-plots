import json
import time
import random
import requests
import os
import pickle

import numpy as np
from numpy.linalg import inv
import pandas as pd
import liftover


def cache_ignore(fn):
    """
    Mark a function as not affecting results (resource sizing, environment setup), so that
    editing it does not invalidate get_cached results of functions that call it.
    """
    fn._cache_ignore = True
    return fn


@cache_ignore
def get_cpu_count():
    """Number of CPUs this process may use (respects affinity / cgroup cpusets where available)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


@cache_ignore
def get_total_memory_gb():
    """Physical memory of the machine in GiB (Linux and macOS)."""
    try:
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30
    except (ValueError, OSError, AttributeError):
        pass
    try:
        import subprocess
        return int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'])) / 2**30
    except Exception:
        return 16.0


@cache_ignore
def get_available_memory_gb():
    """Memory currently available for new allocations in GiB (falls back to total memory)."""
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return get_total_memory_gb()


def random_boolean_array(shape, fraction_true):
    return np.random.rand(*shape) < fraction_true


def get_conditional_expectation(x_2, idxs_2, S):
    n = S.shape[0]
    idxs_1 = np.setdiff1d(np.arange(n), idxs_2)

    S_11 = S[np.ix_(idxs_1, idxs_1)]
    S_12 = S[np.ix_(idxs_1, idxs_2)]

    x_1 = -inv(S_11) @ S_12 @ x_2

    x = np.zeros(n)
    x[np.ix_(idxs_1)] = x_1
    x[np.ix_(idxs_2)] = x_2

    return x


def get_marginal_probabilities(joint_distribution):
    num_snps = joint_distribution.ndim

    # Calculate marginal probabilities for each SNP
    marginals = []
    for i in range(num_snps):
        # Sum over all dimensions except the i-th
        axes = tuple(j for j in range(num_snps) if j != i)
        marginal = np.sum(joint_distribution, axis=axes)
        marginals.append(marginal[0])

    return np.array(marginals)


def get_ld_mtx_from_allele_joint_distribution(joint_distribution):
    # Get the number of SNPs
    num_snps = joint_distribution.ndim

    allele_freqs = get_marginal_probabilities(joint_distribution)

    # Compute SNP variances
    snp_vars = allele_freqs * (1 - allele_freqs)

    # Initialize covariance matrix
    cov_matrix = np.zeros((num_snps, num_snps))

    # Compute covariance matrix
    for i in range(num_snps):
        for j in range(i, num_snps):
            if i == j:
                cov_matrix[i, j] = snp_vars[i]
            else:
                # Marginal distribution for SNPs i and j
                axes = tuple(k for k in range(num_snps) if k != i and k != j)
                marg_ij = np.sum(joint_distribution, axis=axes)

                # Compute covariance
                cov = marg_ij[0, 0] - allele_freqs[i] * allele_freqs[j]

                cov_matrix[i, j] = cov
                cov_matrix[j, i] = cov  # Covariance matrix is symmetric

    # Compute correlation matrix
    corr_matrix = cov_matrix / np.sqrt(np.outer(snp_vars, snp_vars))

    return corr_matrix


def softmax(logits):
    exp_logits = np.exp(logits - np.max(logits))  # Subtract max for numerical stability
    return exp_logits / np.sum(exp_logits)


def get_reduced_ld_mtx(ld_mtx, redundancy_threshold=.9999):
    m = ld_mtx.shape[0]
    row_mappings = np.zeros(m, dtype=int)
    unmapped_rows = np.ones(m, dtype=int)

    for i in range(m):
        if unmapped_rows[i] == 1:
            redundant_rows_mask = (ld_mtx[:,i].T > redundancy_threshold) & (unmapped_rows == 1)
            row_mappings += redundant_rows_mask * i
            unmapped_rows *= (1 - redundant_rows_mask)

    assert sum(unmapped_rows) == 0

    row_idxs = np.arange(m)
    ret_idxs = row_mappings[row_mappings == row_idxs]
    inv_row_mappings = np.zeros(m)
    inv_row_mappings[np.ix_(ret_idxs)] = np.arange(len(ret_idxs), dtype=int)
    inv_row_mappings = inv_row_mappings[np.ix_(row_mappings)]

    return ld_mtx[np.ix_(ret_idxs, ret_idxs)], ret_idxs, inv_row_mappings


def get_nearest_positive_semidefinite(X):
    eigvals, eigvecs = np.linalg.eigh(X)
    eigvals[eigvals < 0] = 0
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def is_positive_semidefinite(X, tol=1e-8):
    eigvals = np.linalg.eigvalsh(X)
    return np.all(eigvals > -tol)


def is_positive_definite(X, tol=1e-8):
    eigvals = np.linalg.eigvalsh(X)
    return np.all(eigvals > tol)


def get_snp_covariance_mtx(ld_mtx, af_vec):
    stdx_vec = np.sqrt(2 * af_vec * (1 - af_vec))
    variance_mtx = ld_mtx * np.outer(stdx_vec, stdx_vec)
    return variance_mtx


def get_n_vec(af, se):
    n_vec = 1 / (2 * af * (1 - af) * se**2)
    return n_vec


def get_n_mtx(n_vec):
    m = len(n_vec)
    n_mtx = np.tile(n_vec, (m, 1))
    n_mtx = np.minimum(n_mtx, n_mtx.T)
    return n_mtx


def get_gram_mtx(ld_mtx, af_vec, n_vec):
    n_mtx = get_n_mtx(n_vec)
    snp_covariance_mtx = get_snp_covariance_mtx(ld_mtx, af_vec)
    return snp_covariance_mtx * n_mtx


def get_effects_variance(ld_mtx, af_vec, effects):
    snp_covariance_mtx = get_snp_covariance_mtx(ld_mtx, af_vec)
    return effects.T @ snp_covariance_mtx @ effects


def get_paged_data_rest(url, get_next_url, get_data):
    data = []
    while url:
        print(f"request = {url}")
        response = requests.get(url)
        if response.status_code == 200:
            json = response.json()
            data.extend(get_data(json))
            url = get_next_url(json)  # URL for the next page
        else:
            print(f"Failed to retrieve data: {response.status_code}")
            time.sleep(random.uniform(5, 20))
    return data


def liftover_df(df, from_='hg19', to='hg38'):
    converter = liftover.get_lifter(from_, to, one_based=True)

    def liftover_coordinates(row):
        chrom = str(row['chr'])
        pos = int(row['pos'])
        try:
            new_pos = converter[chrom][pos]
            if new_pos is not None:
                return new_pos[0][1]
            else:
                return None
        except KeyError:
            return None

    df_lifted = df.copy()
    df_lifted['pos'] = df.apply(liftover_coordinates, axis=1)

    df_lifted = df_lifted.dropna(subset='pos')
    df_lifted = df_lifted.reset_index(drop=True)

    return df_lifted


import hashlib
import inspect
import ast
import textwrap


def build_combined_ast(func, processed_funcs=None):
    """
    Builds a combined AST of a function and all functions it calls (by name),
    plus any function objects it receives as arguments, recursively.
    """
    if processed_funcs is None:
        processed_funcs = set()

    func_name = func.__name__
    if func_name in processed_funcs:
        return None
    processed_funcs.add(func_name)

    # Get source code
    try:
        source = inspect.getsource(func)
    except (OSError, TypeError):
        return None  # Cannot retrieve source code

    # Dedent
    source = textwrap.dedent(source)

    # Parse into AST
    func_ast = ast.parse(source)

    # Collect definitions
    function_defs = [
        node for node in func_ast.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if not function_defs:
        # If no function defs, just treat the entire body as relevant
        function_defs.extend(func_ast.body)

    # A helper method to try to resolve an AST node to a function object.
    # We'll reuse the function's __globals__ to see if this name/attribute
    # references an actual Python function.
    def resolve_ast_node_to_function(node):
        # Example logic; you can refine this to handle deeper chains or skipping built-ins
        obj = None
        if isinstance(node, ast.Name):
            # E.g.:   func_name(...)
            name = node.id
            obj = func.__globals__.get(name, None)
        elif isinstance(node, ast.Attribute):
            # E.g.:   module.func_name(...)
            if isinstance(node.value, ast.Name):
                module_name = node.value.id
                module_obj = func.__globals__.get(module_name, None)
                # If we found the module object, see if it has an attribute
                if module_obj and hasattr(module_obj, node.attr):
                    obj = getattr(module_obj, node.attr)
        # else: Could be a more complex expression, you can expand logic if needed
        if getattr(obj, '_cache_ignore', False):
            return None  # see cache_ignore
        return obj

    # Now define a visitor that checks the Call nodes
    class FuncCallVisitor(ast.NodeVisitor):
        def visit_Call(self, call_node):
            # 1) See if the *callee* is a function name/attr
            callee_obj = resolve_ast_node_to_function(call_node.func)
            if inspect.isfunction(callee_obj):
                # Recursively process that function
                sub_module = build_combined_ast(callee_obj, processed_funcs)
                if sub_module:
                    function_defs.extend(sub_module.body)

            # 2) Also check the *arguments* to this call; if any argument
            #    is a function name/attr, we also process it.
            for arg in call_node.args:
                arg_obj = resolve_ast_node_to_function(arg)
                if inspect.isfunction(arg_obj):
                    sub_module = build_combined_ast(arg_obj, processed_funcs)
                    if sub_module:
                        function_defs.extend(sub_module.body)

            for kw in call_node.keywords:
                kw_obj = resolve_ast_node_to_function(kw.value)
                if inspect.isfunction(kw_obj):
                    sub_module = build_combined_ast(kw_obj, processed_funcs)
                    if sub_module:
                        function_defs.extend(sub_module.body)

            # Visit deeper nodes (so we don't miss nested calls)
            self.generic_visit(call_node)

    visitor = FuncCallVisitor()
    visitor.visit(func_ast)

    return ast.Module(body=function_defs, type_ignores=[])


CACHE_DIR = "working_dir/cache"


def get_cache_key(get_fn, ignore_args, args, kwargs):
    """The cache file stem get_cached uses for a call: function name + hash of its source graph and arguments."""
    # Get function AST
    tree = build_combined_ast(get_fn)
    fn_ast_dump = ast.dump(tree)

    # Get function name
    fn_name = get_fn.__name__

    # Bind the incoming arguments to parameter names
    sig = inspect.signature(get_fn)
    bound_args = sig.bind(*args, **kwargs)
    bound_args.apply_defaults()

    # Convert bound arguments to dict, and drop any "ignored" ones
    arg_dict = dict(bound_args.arguments)
    for arg in ignore_args:
        arg_dict.pop(arg, None)

    # Serialize arguments
    pickled_args = pickle.dumps(arg_dict)

    # For each argument that is a function, also build its AST
    arg_ast_dumps = []
    for k, v in arg_dict.items():
        if inspect.isfunction(v):
            # Reuse the same build_combined_ast
            arg_tree = build_combined_ast(v)
            if arg_tree:
                arg_ast_dumps.append(ast.dump(arg_tree))

    # Combine them into a single blob for hashing
    combined_ast_info = fn_ast_dump.encode() + b"".join(s.encode() for s in arg_ast_dumps)

    # Get hash of function call
    to_hash = combined_ast_info + fn_name.encode() + pickled_args
    hash_object = hashlib.md5(to_hash)
    hash_string = hash_object.hexdigest()

    return f"{fn_name}_{hash_string}"


def get_cached(get_fn, ignore_args=[], invalidate=False, cache_dir=CACHE_DIR):
    os.makedirs(cache_dir, exist_ok=True)

    def wrapped_get_fn(*args, **kwargs):
        file_name = get_cache_key(get_fn, ignore_args, args, kwargs)
        file_path = os.path.join(cache_dir, file_name + ".pkl")

        if not os.path.exists(file_path) or invalidate:
            retval = get_fn(*args, **kwargs)
            with open(file_path, 'wb') as file:
                pickle.dump(retval, file)

        # Reload retval to improve downstream consistency of object serializations
        with open(file_path, 'rb') as file:
            retval = pickle.load(file)

        return retval

    return wrapped_get_fn
