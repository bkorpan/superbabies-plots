import ast

import pandas as pd
import numpy as np

import ukbb
import util


def read_gwas_info(trait_name):
    def infer_type(value):
        try:
            # Try to evaluate the value as a literal (e.g., int, float, list, dict, etc.)
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            # If evaluation fails, return the value as a string
            if value == "nan":
                return None
            else:
                return value

    gwas_info = pd.read_csv(f"gwas_info/{trait_name}.csv", sep=' ', header=None, index_col=0).iloc[:, 0].astype(str)
    gwas_info = gwas_info.apply(infer_type)
    gwas_fields = pd.read_csv(f"gwas_info/{trait_name}_fields.csv", sep=' ', header=None, index_col=0).iloc[:, 0].astype(str)
    return gwas_info, gwas_fields


def get_ukbb_ss_df(ss_df, population):
    if 'chr' in ss_df.columns and 'pos' in ss_df.columns:
        ss_df_unflipped = ss_df.copy()
        ss_df_unflipped.insert(0, 'gfid', ss_df.apply(lambda row: f"{row['chr']}:{row['pos']}:{row['oa']}:{row['ea']}", axis=1))

        ss_df_flipped = ss_df.copy()
        ss_df_flipped.insert(0, 'gfid', ss_df.apply(lambda row: f"{row['chr']}:{row['pos']}:{row['ea']}:{row['oa']}", axis=1))

        if 'beta' in ss_df.columns:
            ss_df_flipped['beta'] = -ss_df_flipped['beta']
        if 'z_score' in ss_df.columns:
            ss_df_flipped['z_score'] = -ss_df_flipped['z_score']
        if 'eaf' in ss_df.columns:
            ss_df_flipped['eaf'] = 1 - ss_df_flipped['eaf']

        idx_df = ukbb.get_idx_df(population)
        ss_df_unflipped = pd.merge(ss_df_unflipped, idx_df, on='gfid', how='inner', suffixes=('_drop', ''))
        ss_df_flipped = pd.merge(ss_df_flipped, idx_df, on='gfid', how='inner', suffixes=('_drop', ''))

        ss_df = pd.concat([ss_df_unflipped, ss_df_flipped])
        ss_df = ss_df[[col for col in ss_df.columns if not col.endswith('_drop')]]
        ss_df = ss_df.drop_duplicates(subset='idx', keep=False)

    elif 'rsid' in ss_df.columns:
        idx_df = ukbb.get_idx_df(population)
        ss_df = pd.merge(ss_df, idx_df, on='rsid', how='inner')
        if 'beta' in ss_df.columns:
            ss_df['beta'] = ss_df.apply(lambda row: row['beta'] if row['alt'] == row['ea'] else -row['beta'], axis=1)
        if 'z_score' in ss_df.columns:
            ss_df['z_score'] = ss_df.apply(lambda row: row['z_score'] if row['alt'] == row['ea'] else -row['z_score'], axis=1)
        if 'eaf' in ss_df.columns:
            ss_df['eaf'] = ss_df.apply(lambda row: row['eaf'] if row['alt'] == row['ea'] else 1 - row['eaf'], axis=1)
    else:
        assert False, "not enough information"

    return ss_df


def get_gwas(trait_name):
    gwas_info, gwas_fields = read_gwas_info(trait_name)

    print(f"Loading {trait_name} GWAS")
    print("GWAS info:")
    print(gwas_info)

    gwas_path = f"working_dir/GWASes/{gwas_info['ss_file_name']}"
    separator = gwas_info['separator']
    if separator == " ":
        # some files (e.g. CKDGen) pad columns with runs of spaces; any whitespace run is one delimiter
        separator = r"\s+"
    ss_df = pd.read_csv(gwas_path, sep=separator, low_memory=False)

    gwas_fields_dict = gwas_fields.to_dict()
    gwas_fields_dict = {value: key for key, value in gwas_fields_dict.items()}
    ss_df = ss_df.rename(columns=gwas_fields_dict)

    ss_df['ea'] = ss_df['ea'].str.upper()
    ss_df['oa'] = ss_df['oa'].str.upper()

    if 'pos' in ss_df.columns:
        ss_df['pos'] = ss_df['pos'].astype(int)

    ss_df = get_ukbb_ss_df(ss_df, gwas_info['population'])

    ss_df['z_score'] = ss_df['beta'] / ss_df['se']

    if 'eaf' in ss_df.columns:
        ss_df['af'] = ss_df['eaf']

    if 'N_eff' in ss_df.columns:
        if 'N_eff_correction' in gwas_info.index:
            ss_df['N_eff'] *= gwas_info['N_eff_correction']

        pheno_std = (np.sqrt(2 * ss_df['N_eff'] * ss_df['af'] * (1 - ss_df['af'])) * ss_df['se']).mean()
        gwas_info['std'] = pheno_std

    if not 'N_eff' in ss_df.columns:
        if 'std' in gwas_info.index:
            std = gwas_info['std']
        else:
            std = 1
        ss_df['N_eff'] = util.get_n_vec(ss_df['af'], ss_df['se'] / std)

    ss_df = ss_df[['gfid', 'rsid', 'chr', 'pos', 'ref', 'alt', 'idx', 'af', 'beta', 'se', 'p_value', 'z_score', 'N_eff']]
    ss_df = ss_df.sort_values(by='idx')
    ss_df.reset_index(drop=True, inplace=True)

    print(f"Done loading {trait_name} GWAS")

    return ss_df, gwas_info
