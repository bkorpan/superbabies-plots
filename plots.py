import os
import textwrap
from dataclasses import dataclass, field
from typing import List, Optional, Union

import numpy as np
import scipy.stats as stats
import matplotlib, matplotlib.pyplot as plt, matplotlib.ticker as ticker
matplotlib.use('Agg')


@dataclass
class PlotConfig:
    """Configuration for plot generation to reduce parameter passing."""
    plot_title: str
    effects_label: str = "effects (SDs)"
    edits_label: str = "number of edits"
    effect_scale: float = 1.0
    num_edits_to_plot: List[int] = field(default_factory=lambda: [100, 300, 500, 1000])
    output_dir: str = './output_dir'
    plot_true_effects: bool = False
    title_fontsize: int = 18
    risk_plot: bool = False
    thresholds: Optional[List[Union[float, None]]] = None
    
    def get_max_edits(self) -> int:
        """Return the maximum number of edits to plot."""
        return max(self.num_edits_to_plot)


def plot_editing_power_multiple_curves(edit_dfs, curve_labels, num_edits_to_plot=[1000], risk_plot=False, thresholds=None, output_dir='./output_dir', plot_true_effects=False, effect_scale=1, plot_title='effects of k edits with n samples', effects_label='effects (SDs)', edits_label='number of edits', title_fontsize=20, output_name=None):
    # output_name names the output folder and files; defaults to plot_title (plots sharing a title need distinct names)
    output_name = output_name or plot_title

    def plot_edits(edit_df, curve_label, threshold):
        num_edits = np.insert(np.array(edit_df['num_edits']), 0, 0)
        label = curve_label
        if plot_true_effects and 'true_effect' in edit_df.columns:
            effects = np.array(edit_df['true_effect']) * effect_scale
            label += " true"
        else:
            effects = np.array(edit_df['expected_effect']) * effect_scale
        num_edits = edit_df['num_edits']
        if risk_plot:
            if threshold is None:
                effects = np.exp(effects) - 1
            else:
                effects = (1 - stats.norm.cdf(threshold - effects)) / (1 - stats.norm.cdf(threshold)) - 1
        plt.plot(num_edits, effects, label=label)

    os.makedirs(output_dir + '/' + output_name, exist_ok=True)

    for max_edits in num_edits_to_plot:
        plt.figure(figsize=(9, 5))

        for i in range(len(edit_dfs)):
            if thresholds is not None:
                threshold = thresholds[i]
            else:
                threshold = None
            plot_edits(edit_dfs[i].head(max_edits + 1), curve_labels[i], threshold)

        plt.grid(True)
        plt.suptitle(plot_title, fontsize=title_fontsize)
        plt.xlabel(edits_label, fontsize=16)
        plt.ylabel(effects_label, fontsize=16)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., fontsize=14)
        plt.subplots_adjust(right=.68, bottom=.15)
        plt.tick_params(axis='both', which='major', labelsize=14)
        if risk_plot:
            formatter = ticker.FuncFormatter(lambda x, pos: f'{x * 100:.0f}%')
            ax = plt.gca()
            ax.yaxis.set_major_formatter(formatter)
            plt.ylim(-1, 0)
        plt.tight_layout()
        plt.savefig(output_dir + '/' + output_name + '/' + output_name + f'_max_{max_edits}_edits.png', dpi=600)
        plt.close()




def plot_editing_power_simple(edit_df, num_edits_to_plot=[1000], output_dir='./output_dir', effect_scale=1, plot_title='effects vs number of edits', effects_label='effects (SDs)'):
    os.makedirs(output_dir + '/' + plot_title, exist_ok=True)

    for max_edits in num_edits_to_plot:
        num_edits = np.array(edit_df['num_edits'])
        if np.max(num_edits > max_edits) > 0:
            last_edit_idx = np.argmax(num_edits > max_edits)
        else:
            last_edit_idx = len(num_edits) - 1
        plot_df = edit_df.head(last_edit_idx)

        expected_effects = np.insert(np.array(plot_df['expected_effect']), 0, 0) * effect_scale
        num_edits = np.insert(np.array(plot_df['num_edits']), 0, 0)
        plt.plot(num_edits, expected_effects)

        plt.grid(True)
        plt.suptitle(plot_title, fontsize=18)
        plt.xlabel('number of edits', fontsize=16)
        plt.ylabel(effects_label, fontsize=16)
        plt.tick_params(axis='both', which='major', labelsize=14)
        plt.tight_layout()
        plt.savefig(output_dir + '/' + plot_title + '/' + plot_title + f'_max_{max_edits}_edits.png', dpi=600)
        plt.close()


def plot_editing_power_disease_risk(plot_df, max_edits=100, separate_plots=False, effect_scale=1, plot_title='Reduction in disease risk with editing', effects_label='% risk reduction', highlighted_disease=None, output_dir='./output_dir'):
    os.makedirs(output_dir, exist_ok=True)

    separate_plots = separate_plots or len(plot_df) == 1
    fig = plt.figure(figsize=(8, 6))

    for _, row in plot_df.iterrows():
        expected_effects = np.insert(np.array(row['edit_df']['expected_effect']), 0, 0) * effect_scale
        num_edits = np.insert(np.array(row['edit_df']['num_edits']), 0, 0)
        risk = 100 * (np.exp(expected_effects) - 1)

        if not separate_plots:
            legend_label = textwrap.fill(row['trait_name'], width=15)
            if highlighted_disease is not None:
                if highlighted_disease == row['trait_name']:
                    plt.plot(num_edits, risk, label=legend_label, linewidth=2)
                else:
                    plt.plot(num_edits, risk, label=legend_label, alpha=.5)
            else:
                plt.plot(num_edits, risk, label=legend_label)
        else:
            plt.figure()
            plt.plot(num_edits, risk)

        if separate_plots:
            plot_title = 'Reduction in ' + row['trait_name'] + ' risk with editing'
            plt.title(plot_title, fontsize=18)
            plt.xlim(0, max_edits)
            plt.xlabel('number of edits', fontsize=16)
            plt.ylabel(effects_label, fontsize=16)
            plt.tick_params(axis='both', which='major', labelsize=14)
            plt.tight_layout()
            plt.savefig(output_dir + '/' + plot_title + '.png', dpi=600)
            plt.close()

    if not separate_plots:
        plt.title(plot_title, fontsize=18)
        plt.xlim(0, max_edits)
        plt.xlabel('number of edits', fontsize=16)
        plt.ylabel(effects_label, fontsize=16)
        legend = plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., fontsize=14)
        legend_width = legend.get_window_extent().width / fig.dpi
        figsize = fig.get_size_inches()
        fig.set_size_inches(figsize[0] + legend_width, figsize[1])
        plt.subplots_adjust(right=.68, bottom=.15)
        plt.tick_params(axis='both', which='major', labelsize=14)
        plt.tight_layout()
        plt.savefig(output_dir + '/' + plot_title + '.png', dpi=600)
        plt.close()


def plot_editing_power_disease_risk_simple(edit_df, max_edits=100, effect_scale=1, disease_name='', effects_label='% risk reduction', output_dir='./output_dir'):
    os.makedirs(output_dir, exist_ok=True)

    expected_effects = np.insert(np.array(edit_df['expected_effect']), 0, 0) * effect_scale
    num_edits = np.insert(np.array(edit_df['num_edits']), 0, 0)
    risk = 100 * (np.exp(expected_effects) - 1)

    plt.figure()
    plt.plot(num_edits, risk)
    plot_title = 'Reduction in ' + disease_name + ' risk with editing'
    plt.title(plot_title, fontsize=18)
    plt.xlim(0, max_edits)
    plt.xlabel('number of edits', fontsize=16)
    plt.ylabel(effects_label, fontsize=16)
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.tight_layout()
    plt.savefig(output_dir + '/' + plot_title + '.png', dpi=600)
    plt.close()


def manhattan_plot(gwas_df, plot_loci=None, min_neglog10_pvalue=3, max_neglog10_pvalue=30, plot_size=(12,6), plot_title="manhattan", output_dir="output_dir"):

    # Ensure the data is sorted by chromosome and position
    gwas_df = gwas_df.sort_values(['chr', 'pos'])

    # Create a new column for -log10(pvalue)
    gwas_df['-log10(pvalue)'] = np.minimum(-np.log10(gwas_df['pvalue']), max_neglog10_pvalue)
    gwas_df = gwas_df[gwas_df['-log10(pvalue)'] >= min_neglog10_pvalue].copy()

    # Set up the plot
    if plot_loci is not None:
        fig, axs = plt.subplots(1, len(plot_loci), sharey=True, figsize=plot_size)

    # Define colors for each chromosome
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']
    gwas_df['color'] = gwas_df['chr'].apply(lambda x: colors[(int(x) if x != "X" else 23) % len(colors)])

    significance_threshold = -np.log10(5e-8)

    if plot_loci is None:
        # Plot each chromosome
        x_labels = []
        x_labels_pos = []
        current_pos = 0

        for chrom in gwas_df['chr'].unique():
            chrom_data = gwas_df[gwas_df['chr'] == chrom]

            plt.scatter(chrom_data['pos'] + current_pos, chrom_data['-log10(pvalue)'], c=chrom_data['color'], s=10)

            x_labels.append(chrom)
            x_labels_pos.append(current_pos + (chrom_data['pos'].max() - chrom_data['pos'].min()) / 2)

            current_pos += chrom_data['pos'].max()

        plt.xticks(x_labels_pos, x_labels)

        # Add a horizontal line for the significance threshold
        plt.axhline(y=significance_threshold, color='r', linestyle='--')

        plt.xlabel('Genomic Position')
        plt.ylabel('-log10(p-value)')
        plt.title(plot_title)
    else:
        for i, (locus, ax) in enumerate(zip(plot_loci, np.atleast_1d(axs))):
            # Plot the specified chromosome
            locus_data = gwas_df[(gwas_df['chr'] == locus[0]) & (gwas_df['pos'] >= locus[1][0]) & (gwas_df['pos'] < locus[1][1])]
            ax.scatter(locus_data['pos'], locus_data['-log10(pvalue)'], c='k', s=10)
            ax.set_title(locus[2], fontsize=18)
            ax.set_xlabel('Genomic Position', fontsize=16)

            if i == 0:
                ax.set_ylabel('-log10(p-value)', fontsize=16)

            if i == len(plot_loci) - 1:
                ax.axhline(y=significance_threshold, color='r', linestyle='--', label="genome-wide significance threshold")
            else:
                ax.axhline(y=significance_threshold, color='r', linestyle='--')

            ax.tick_params(axis='both', which='major', labelsize=16)

            if locus[3] is not None:
                ax.axvline(x=locus[3][0], color='b', linestyle='--')
                if i == len(plot_loci) - 1:
                    ax.axvline(x=locus[3][1], color='b', linestyle='--', label="gene boundaries")
                else:
                    ax.axvline(x=locus[3][1], color='b', linestyle='--')

            if i == len(plot_loci) - 1:
                ax.legend(fontsize=14, loc="upper right")

    plt.tight_layout()
    plt.savefig(output_dir + '/' + plot_title + '.png', dpi=600)
    plt.close()
