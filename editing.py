import numpy as np
import pandas as pd


def get_parental_alleles_only_factors(efs):
    """
    Per-variant expected number of edits and expected number of unwanted copies removed when a
    variant is only edited if at least one parent carries the target allele. efs is the
    frequency of the unwanted allele; parents are drawn from the population in Hardy-Weinberg
    proportions, so both parents lack the target allele with probability efs**4, in which case
    the embryo is homozygous for the unwanted allele and is left unedited.
    """
    expected_edits = 1 - (1 - efs)**2 - efs**4
    expected_copies_removed = 2 * (efs - efs**4)
    return expected_edits, expected_copies_removed


def get_effect_sorted_df(df, parental_alleles_only, homozygous_only):
    effects_abs = np.array(df['mean'].abs())

    if 'dose' in df.columns:
        if parental_alleles_only:
            raise ValueError("parental_alleles_only needs parental genotypes, which known-target (dose) data does not have")
        elif homozygous_only:
            edit_dose = np.array(df.apply(lambda row: 0 if row['dose'] == 1 else row['dose'] if row['mean'] < 0 else 2 - row['dose'], axis=1))
        else:
            edit_dose = np.array(df.apply(lambda row: row['dose'] if row['mean'] < 0 else 2 - row['dose'], axis=1))
        effects_sort = effects_abs * edit_dose
    else:
        if parental_alleles_only:
            efs = np.array(df.apply(lambda row: row['af'] if row['mean'] < 0 else 1 - row['af'], axis=1))
            expected_edits, expected_copies_removed = get_parental_alleles_only_factors(efs)
            with np.errstate(divide='ignore', invalid='ignore'):
                effects_sort = effects_abs * expected_copies_removed / expected_edits
        elif homozygous_only:
            effects_sort = effects_abs
        else:
            eafs = np.array(df.apply(lambda row: row['af'] if row['mean'] < 0 else 1 - row['af'], axis=1))
            effects_sort = effects_abs * 2*eafs / (1 - (1 - eafs)**2)

    sorted_df = df.copy()
    sorted_df['effect_sort'] = effects_sort
    if 'dose' in df.columns:
        sorted_df['edit_dose'] = edit_dose
    sorted_df = sorted_df.sort_values(by='effect_sort', ascending=False)
    sorted_df = sorted_df.drop('effect_sort', axis=1)
    sorted_df = sorted_df.reset_index(drop=True)
    return sorted_df


def get_interpolated_editing_power(edit_df, max_edits):
    num_edits = np.insert(np.array(edit_df['num_edits']), 0, 0)
    effects = np.insert(np.array(edit_df['expected_effect']), 0, 0)

    num_edits_interp = np.linspace(0, max_edits, max_edits + 1)
    effects_interp = np.interp(num_edits_interp, num_edits, effects)

    interp_df = pd.DataFrame()
    interp_df['num_edits'] = num_edits_interp
    interp_df['expected_effect'] = effects_interp

    if 'true_effect' in edit_df.columns:
        true_effects = np.insert(np.array(edit_df['true_effect']), 0, 0)
        true_effects_interp = np.interp(num_edits_interp, num_edits, effects)
        interp_df['true_effect'] = true_effects_interp

    return interp_df


def get_editing_power(df, max_edits, decrease=False, parental_alleles_only=False, homozygous_only=False, interpolate=False):
    known_targets = 'dose' in df.columns
    df = df.copy()
    df['mean'] = df['mean'].astype(float)

    include_true_effects = 'true_effect' in df.columns 

    if decrease:
        df['mean'] = -df['mean']
        if include_true_effects:
            df['true_effect'] = -df['true_effect']

    df = get_effect_sorted_df(df, parental_alleles_only, homozygous_only)
    df['mean_abs'] = df['mean'].abs()

    if not known_targets:
        if parental_alleles_only:
            efs = np.where(df['mean'] < 0, df['af'], 1 - df['af'])
            expected_edits, expected_copies_removed = get_parental_alleles_only_factors(efs)
            expected_effects = np.cumsum(np.array(df['mean_abs']) * expected_copies_removed)
            if include_true_effects:
                true_effects = np.where(df['mean'] > 0, df['true_effect'], -df['true_effect'])
                true_effects = np.cumsum(true_effects * expected_copies_removed)
            num_edits = np.cumsum(expected_edits)
        elif homozygous_only:
            efs = np.where(df['mean'] < 0, df['af'], 1 - df['af'])
            expected_effects = 2 * np.cumsum(np.array(df['mean_abs']) * efs)
            if include_true_effects:
                true_effects = np.where(df['mean'] > 0, df['true_effect'], -df['true_effect'])
                true_effects = 2 * np.cumsum(true_effects * efs)
            num_edits = np.cumsum(efs**2)
        else:
            efs = np.where(df['mean'] < 0, df['af'], 1 - df['af'])
            expected_effects = 2 * np.cumsum(np.array(df['mean_abs']) * efs)
            if include_true_effects:
                true_effects = np.where(df['mean'] > 0, df['true_effect'], -df['true_effect'])
                true_effects = 2 * np.cumsum(true_effects * efs)
            num_edits = np.cumsum(1 - (1 - efs)**2)
    else:
        df = df[df['edit_dose'] > 0]
        df = df.reset_index(drop=True)
        expected_effects = np.cumsum(np.array(df['mean_abs']) * np.array(df['edit_dose']))
        num_edits = np.arange(len(df)) + 1

    if np.max(num_edits > max_edits) > 0:
        if not known_targets:
            last_idx = np.argmax(num_edits > max_edits)
        else:
            last_idx = max_edits - 1

        num_edits = num_edits[0:last_idx+1]
        expected_effects = expected_effects[0:last_idx+1]
        df = df.head(last_idx+1)
        if include_true_effects:
            true_effects = true_effects[0:last_idx+1]

    df['num_edits'] = num_edits

    df['pre'] = df.apply(lambda row: row['alt'] if row['mean'] < 0 else row['ref'], axis=1)
    df['post'] = df.apply(lambda row: row['ref'] if row['mean'] < 0 else row['alt'], axis=1)

    if decrease:
        df['expected_effect'] = -expected_effects
        df['mean'] = -df['mean']
        if include_true_effects:
            df['true_effect'] = -true_effects
    else:
        df['expected_effect'] = expected_effects
        if include_true_effects:
            df['true_effect'] = true_effects

    if interpolate:
        df = get_interpolated_editing_power(df, max_edits)

    return df.reset_index(drop=True)
