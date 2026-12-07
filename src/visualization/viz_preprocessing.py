import dataclasses

import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import MaxNLocator
try:
    import seaborn as sns
except ImportError:
    sns = None
from pathlib import Path
from typing import Tuple, Dict, Any
import datetime as dt
import src.visualization.save as save
if sns is not None:
    sns.set_theme(style='white')


def _save_figure(
    figure: plt.Figure,
    processing_step: str,
    name: str,
    figure_path: Path | None = None,
) -> None:
    if figure_path is not None:
        save.figure_path = Path(figure_path)
    save.savefig(figure, processing_step=processing_step, name=name)


def plot_PSD(freq: np.ndarray, psd: np.ndarray, title: str='', figure_path: Path | None = None):
    f, ax = plt.subplots()
    if sns is not None:
        sns.heatmap(data=psd, cbar=True, norm=LogNorm())
    else:
        image = ax.imshow(psd, aspect="auto", interpolation="nearest", norm=LogNorm())
        f.colorbar(image, ax=ax)
    xticks = np.sort(np.concatenate([np.arange(0, psd.shape[1], 100), [60/freq[-1] * psd.shape[1]]]))
    xticklabels = np.sort(np.concatenate([freq[::100],[60]])).astype(int)

    # ax.set_xticks(np.arange(0, psd.shape[1], 100), freq[::100].astype(int))
    # ax.set_xticks(np.arange(0, psd.shape[1], 100), xticks.astype(int))
    ax.set_xticks(xticks, xticklabels)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_yticks([])
    ax.set_ylabel('Channels')
    ax.set_title(title)
    plt.tight_layout()
    ax.invert_yaxis()

    _save_figure(f, processing_step='preprocessing', name=title, figure_path=figure_path)
    plt.close('all')


def plot_heatmap(
    data: np.ndarray, xticks=None, yticks=None, title: str = '', figure_path: Path | None = None,
    *, output_path: Path | None = None, row_shanks: np.ndarray | None = None,
    xlabel: str = 'Time (s)', colorbar_label: str = 'RMS (uV)', norm: Normalize | None = None,
) -> None:
    """Save a heatmap of data shaped (channel rows, time or frequency bins).

    Tick dictionaries supply bin indices and labels in the requested axis
    units. row_shanks is an optional integer array of length channel rows,
    ordered in contiguous shank groups. The colorbar label specifies the
    data units and norm controls the color scale. Save to output_path when
    provided, or use the legacy figure_path directory and title to name it.
    """
    f, ax = plt.subplots()
    if sns is not None:
        ax = sns.heatmap(data=data, ax=ax, cbar=True, cbar_kws={'label': colorbar_label}, norm=norm)
        cbar = ax.collections[0].colorbar
        bin_center_offset = 0.5
    else:
        origin = 'upper' if output_path is not None else None
        image = ax.imshow(data, aspect="auto", interpolation="nearest", norm=norm, origin=origin)
        cbar = f.colorbar(image, ax=ax, label=colorbar_label)
        bin_center_offset = 0.0
    cbar.ax.tick_params(labelsize=10)

    ax.set_xlabel(xlabel)
    ax.set_ylabel('Channel')
    if title:
        ax.set_title(title)
    if xticks is not None:
        # ax.set_xticks(np.arange(rms_data.shape[1]), xticks.astype(int))
        # ax.set_xticks(xticks, xticks.astype(int))
        ticks = xticks['ticks']
        if output_path is not None:
            ticks = np.asarray(ticks) + bin_center_offset
        ax.set_xticks(ticks, xticks['labels'])
        ax.tick_params(axis='x', labelsize=10, labelrotation=90)
    if row_shanks is not None:
        shank_starts = np.flatnonzero(np.diff(row_shanks)) + 1
        for start in shank_starts:
            ax.axhline(start + bin_center_offset - 0.5, color='white', linestyle='--', linewidth=1.2)
        edges = np.r_[0, shank_starts, len(row_shanks)]
        centers = (edges[:-1] + edges[1:] - 1) / 2 + bin_center_offset
        ax.set_yticks(centers, [f'Shank {row_shanks[start]}' for start in edges[:-1]])
        ax.set_ylabel('')
    elif yticks is not None:
        # ax.set_yticks(np.arange(rms_data.shape[0]), yticks.astype(int))
        ax.set_yticks(yticks['ticks'], yticks['labels'])
    else:
        ax.set_yticks([])

    ax.invert_yaxis()
    plt.tight_layout()
    # plt.show()
    if output_path is None:
        _save_figure(f, processing_step='preprocessing', name=title, figure_path=figure_path)
        plt.close('all')
    else:
        try:
            f.savefig(output_path, dpi=150, facecolor='white')
        finally:
            plt.close(f)


def plot_IBL_metrics_NP1(data_dict: Dict[str, Any], tag: str, figure_path: Path | None = None) -> None:
    keys = ['AP_full_rms', 'AP_full_db', 'LFP_full_rms', 'LFP_full_db',
            'AP_reduced_rms', 'AP_reduced_db', 'LFP_reduced_rms', 'LFP_reduced_db']
    for key in keys:
        if key in data_dict.keys():
            dtype, size, _ = key.split('_')
            if size == 'reduced':
                xticks = data_dict['AP_reduced_rms_times']
            else:
                xticks = None

            plot_heatmap(
                data_dict[key],
                xticks=xticks,
                title=tag + ' ' + key.replace('_', ' '),
                figure_path=figure_path,
            )


def plot_IBL_metrics(data_dict: Dict[str, Any], tag: str, figure_path: Path | None = None) -> None:
    keys = ['AP_full_rms', 'AP_full_db', 'AP_reduced_rms', 'AP_reduced_db']
    for key in keys:
        if key in data_dict.keys():
            dtype, size, _ = key.split('_')
            if size == 'reduced':
                xticks = data_dict['AP_reduced_rms_times']
            else:
                xticks = None

            plot_heatmap(
                data_dict[key],
                xticks=xticks,
                title=tag + ' ' + key.replace('_', ' '),
                figure_path=figure_path,
            )


def plot_sample_data(data: np.ndarray, t1_ix: int = 0, t2_ix: int = None, sample_freq: float = 30000, tag: str = '',
                     processing_step: str = 'undefined_step', event_times: list[np.ndarray] = None,
                     comparison_data: np.ndarray = None, plot_step=10, figure_path: Path | None = None) -> None:
    if t2_ix is None:
        t2_ix = data.shape[1]

    f, ax = plt.subplots()
    subdata = data[:5, t1_ix:t2_ix]
    subdata = sp.stats.zscore(subdata, axis=1)
    for i in range(subdata.shape[0]):
        ax.plot(subdata[i] + i * plot_step, 'k', linewidth=0.5)
        # ax.plot(subdata[i], 'k')

    ax.set_xlabel('Time')
    ax.set_ylabel('Voltage')
    # ax.set_title(tag)
    # ax.set_title('Sample electrophysiology traces')
    xlabels = np.linspace(t1_ix / sample_freq, t2_ix / sample_freq, 5)
    xlabels = np.around(xlabels, decimals=2)
    ax.set_xticks(ticks=np.linspace(0, t2_ix-t1_ix, 5), labels=xlabels)
    plt.xlim(0, t2_ix-t1_ix)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.yaxis.set_ticklabels([])

    if event_times is not None:
        for event_group in event_times:
            for t in event_group:
                # ax.axvline(t, color='r', linestyle='--', linewidth=1, alpha=0.7)
                ax.axvline(t, linestyle='--', linewidth=1, alpha=0.7)

    if comparison_data is not None:
        if comparison_data.ndim == 1:
            comparison_data = comparison_data[t1_ix:t2_ix]
            comparison_data = sp.stats.zscore(comparison_data)
            ax.plot(comparison_data + subdata.shape[0] * 10, 'r', linewidth=0.5)
        else:
            comparison_data = comparison_data[:, t1_ix:t2_ix]
            comparison_data = sp.stats.zscore(comparison_data, axis=1)
            for i in range(comparison_data.shape[0]):
                ax.plot(comparison_data[i] + (subdata.shape[0] + i) * plot_step, 'r', linewidth=0.5)

    # ax.set_yticks(np.arange(0, nchannels, 10))
    plt.tight_layout()
    _save_figure(
        f,
        processing_step=processing_step,
        name='{}_sample_data'.format(tag),
        figure_path=figure_path,
    )
    plt.close('all')

    print("Saved sample data plot as {}_sample_data.png".format(tag))


def plot_onset_offset(data: np.ndarray, event_times: list[np.ndarray], t1_ix: int = 0, t2_ix: int = None, sample_freq: float = 30000, tag: str = '',
                     processing_step: str = 'undefined_step', comparison_data: np.ndarray = None,
                     plot_step=10, figure_path: Path | None = None) -> None:
    if t2_ix is None:
        t2_ix = data.shape[1]

    f, ax = plt.subplots()
    subdata = data[:5, t1_ix:t2_ix]
    subdata = sp.stats.zscore(subdata, axis=1)
    for i in range(subdata.shape[0]):
        ax.plot(subdata[i] + i * plot_step, 'k', linewidth=0.5)
        # ax.plot(subdata[i], 'k')

    ax.set_xlabel('Time')
    ax.set_ylabel('Voltage')
    # ax.set_title(tag)
    xlabels = np.linspace(t1_ix / sample_freq, t2_ix / sample_freq, 5)
    xlabels = np.around(xlabels, decimals=2)
    ax.set_xticks(ticks=np.linspace(0, t2_ix-t1_ix, 5), labels=xlabels)
    plt.xlim(0, t2_ix-t1_ix)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.yaxis.set_ticklabels([])

    for t in event_times[0]:
        ax.axvline(t, color='g', linestyle='--', linewidth=1, alpha=0.7)
    for t in event_times[1]:
        ax.axvline(t, color='r', linestyle='--', linewidth=1, alpha=0.7)

    if comparison_data is not None:
        if comparison_data.ndim == 1:
            comparison_data = comparison_data[t1_ix:t2_ix]
            comparison_data = sp.stats.zscore(comparison_data)
            ax.plot(comparison_data + subdata.shape[0] * 10, 'r', linewidth=0.5)
        else:
            comparison_data = comparison_data[:, t1_ix:t2_ix]
            comparison_data = sp.stats.zscore(comparison_data, axis=1)
            for i in range(comparison_data.shape[0]):
                ax.plot(comparison_data[i] + (subdata.shape[0] + i) * plot_step, 'r', linewidth=0.5)

    # ax.set_yticks(np.arange(0, nchannels, 10))
    plt.tight_layout()
    _save_figure(
        f,
        processing_step=processing_step,
        name='{}_sample_data'.format(tag),
        figure_path=figure_path,
    )
    plt.close('all')

    print("Saved sample data plot as {}_sample_data.png".format(tag))


def plot_stats(stats_dict: dict, tag: str, processing_step: str, figure_path: Path | None = None) -> None:
    f, ax = plt.subplots()
    plt.scatter(stats_dict['median'], stats_dict['std'], s=1)
    plt.title('Median vs. Std')
    plt.tight_layout()
    _save_figure(
        f,
        processing_step=processing_step,
        name='{}_std-median'.format(tag),
        figure_path=figure_path,
    )

    f, ax = plt.subplots()
    plt.hist(stats_dict['std'], bins=20)
    plt.title('Std histogram')
    plt.tight_layout()
    _save_figure(
        f,
        processing_step=processing_step,
        name='{}_std-hist'.format(tag),
        figure_path=figure_path,
    )

    plt.close('all')
