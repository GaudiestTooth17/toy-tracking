"""
Analyze the autoencoders I've made
"""
from collections import defaultdict
from tqdm import tqdm
import matplotlib.pyplot as plt
import ml
import networkx as nx
import numpy as np
import os
import pathlib
import re


def main():
    all_autoencoder_files = [f for f in os.listdir(ml.AUTOENCODER_CACHE_DIR)]
    params_to_ae = dict((extract_parameters(fname),
                         ml.load_autoencoder(ml.AUTOENCODER_CACHE_DIR / pathlib.Path(fname), 14))
                        for fname in all_autoencoder_files)
    params_to_graph = defaultdict(nx.DiGraph)
    get_dataset = init_get_dataset()
    training_map_to_pos = defaultdict(lambda: None)
    map_map_fvu = defaultdict(lambda: defaultdict(list))
    for (training_map, tick_range), autoencoder in tqdm(params_to_ae.items()):
        if tick_range != (50, 100):
            continue
        G = params_to_graph[training_map, tick_range]
        for other_map in ml.TRAINING_DATASETS:
            dataset = get_dataset(other_map, tick_range)
            map_map_fvu[training_map][other_map].append(
                ml.fraction_of_variance_unexplained(dataset, autoencoder.reconstruct(dataset))
            )
            G.add_edge(
                training_map, other_map,
                weight=map_map_fvu[training_map][other_map][-1]
            )

        # draw graph
        fig = plt.figure(figsize=(12, 12))
        if training_map_to_pos[training_map] is None:
            training_map_to_pos[training_map] = nx.spring_layout(G)
        nx.draw_networkx_nodes(G, pos=training_map_to_pos[training_map])
        nx.draw_networkx_labels(G, pos=training_map_to_pos[training_map])
        nx.draw_networkx_edges(G, pos=training_map_to_pos[training_map])
        nx.draw_networkx_edge_labels(G, pos=training_map_to_pos[training_map],
                                     edge_labels={(u, v): f'{G.edges[u, v]["weight"]:.4f}' for u, v in G.edges})
        plt.savefig(ml.name_autoencoder_file(training_map, tick_range, '.png'))
        plt.close(fig)

    # Make heat map of the fraction of variance unexplained values
    fig, ax = plt.subplots()
    avg_fvu = np.empty((len(map_map_fvu), len(map_map_fvu)))
    map_name_to_idx = {name: i for i, name in enumerate(map_map_fvu)}
    for map0 in map_map_fvu:
        for map1, fvus in map_map_fvu[map0].items():
            avg_fvu[map_name_to_idx[map0]][map_name_to_idx[map1]] = np.mean(fvus)
    ax.imshow(avg_fvu)
    ax.set_xlabel('Map Autoencoder was Trained On')
    ax.set_xticks(range(len(map_map_fvu)), labels=list(map_map_fvu), rotation=45, rotation_mode='xtick')
    ax.set_ylabel('Fraction of Unexplained Variance when AE is Used On')
    ax.set_yticks(range(len(map_map_fvu)), labels=list(map_map_fvu))
    for map0 in map_map_fvu:
        i = map_name_to_idx[map0]
        for map1, fvus in map_map_fvu[map0].items():
            j = map_name_to_idx[map1]
            ax.text(j, i, f'{avg_fvu[i, j]:.4f}', ha='center', va='center', color='w')
    ax.set_title('Mean FVU across Instantations of the Autoencoder')
    fig.tight_layout()
    plt.show()


def init_get_dataset():
    key_to_dataset = {}
    def get_dataset(map_: str, tick_range: tuple[int, int]):
        k = map_, tick_range
        if k not in key_to_dataset:
            # dataset, hdr = ml.load_data_from_disk(tick_range, None, map_, False, False, '')
            # key_to_dataset[k] = dataset[:, ~np.isin(np.arange(len(hdr)), [hdr['run'], hdr['tick'], hdr['agent']])]
            dataset = np.vstack(ml.load_data_from_disk(tick_range, lambda _, x: x, map_, False, False, '')[0])
            key_to_dataset[k] = dataset
        return key_to_dataset[k]
    return get_dataset


def extract_parameters(fname: str):
    m = re.fullmatch(r'(.+)-ticks-(\d+)-(\d+)-.+\.pt', fname)
    if m is None:
        raise ValueError(f'{fname} does not match the regular expression')
    return m[1], (int(m[2]), int(m[3]))


if __name__ == '__main__':
    main()
