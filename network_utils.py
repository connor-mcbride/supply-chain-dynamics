"""Analysis utilities for supply chain subnetworks."""

from collections import defaultdict, deque
from collections.abc import Iterable
import random

import matplotlib.pyplot as plt
import networkx as nx


def calculate_diversity_coefficient(subnetwork: nx.Graph) -> float:
    """Return the fraction of edges that are extra same-color inputs.

    For each target node and edge color, the first incoming edge is required;
    any additional incoming edges of that color count as extra edges.
    """
    edge_count = subnetwork.number_of_edges()
    if edge_count == 0:
        return 0.0

    target_color_counts = defaultdict(int)
    for _, target, data in subnetwork.edges(data=True):
        color = data.get("color")
        if color is not None:
            target_color_counts[(target, color)] += 1

    extra_edges = sum(count - 1 for count in target_color_counts.values() if count > 1)
    return extra_edges / edge_count


def _cascade_model(subnetwork: nx.Graph):
    """Build indexed incoming requirements and supplier-to-consumer edges."""
    nodes = list(subnetwork)
    node_index = {node: index for index, node in enumerate(nodes)}
    outgoing = [[] for _ in nodes]
    requirement_index = {}
    initial_counts = []

    for source, target, data in subnetwork.edges(data=True):
        color = data.get("color")
        if color is None:
            continue

        target_index = node_index[target]
        requirement = (target_index, color)
        count_index = requirement_index.get(requirement)
        if count_index is None:
            count_index = len(initial_counts)
            requirement_index[requirement] = count_index
            initial_counts.append(0)

        initial_counts[count_index] += 1
        outgoing[node_index[source]].append((target_index, count_index))

    return nodes, outgoing, initial_counts


def _cascade_size(
    start_index: int,
    outgoing,
    initial_counts,
    remaining_counts,
    failed_marker,
    trial_id: int,
) -> int:
    """Return failed-node count, restoring edge counts for the next trial."""
    failed_marker[start_index] = trial_id
    queue = deque([start_index])
    changed_requirements = []
    failed_count = 1

    while queue:
        failed_supplier = queue.popleft()
        for consumer, requirement_index in outgoing[failed_supplier]:
            if failed_marker[consumer] == trial_id:
                continue
            remaining_counts[requirement_index] -= 1
            changed_requirements.append(requirement_index)
            if remaining_counts[requirement_index] == 0:
                failed_marker[consumer] = trial_id
                failed_count += 1
                queue.append(consumer)

    for requirement_index in changed_requirements:
        remaining_counts[requirement_index] = initial_counts[requirement_index]

    return failed_count


def calculate_cascade_index(
    subnetwork: nx.Graph,
    *,
    sample_size: int | None = None,
    seed: int | None = None,
) -> float:
    """Return the expected failed-node fraction after one uniform seed failure.

    By default, the expectation is computed exactly over every starting node.
    For large graphs, ``sample_size`` can estimate it from a uniform sample of
    starting nodes without replacement. If ``sample_size`` is at least the
    number of nodes, the exact result is computed.
    """
    if not subnetwork.is_directed():
        raise ValueError("Cascade index requires a directed subnetwork.")

    nodes, outgoing, initial_counts = _cascade_model(subnetwork)
    node_count = len(nodes)
    if node_count == 0:
        return 0.0

    if sample_size is not None:
        if sample_size <= 0:
            raise ValueError("sample_size must be positive.")
        if sample_size < node_count:
            nodes_to_simulate = random.Random(seed).sample(
                range(node_count), sample_size
            )
        else:
            nodes_to_simulate = range(node_count)
    else:
        nodes_to_simulate = range(node_count)

    total_failed = 0
    remaining_counts = initial_counts.copy()
    failed_marker = [0] * node_count
    for trial_id, start_index in enumerate(nodes_to_simulate, start=1):
        total_failed += _cascade_size(
            start_index,
            outgoing,
            initial_counts,
            remaining_counts,
            failed_marker,
            trial_id,
        )

    return total_failed / (len(nodes_to_simulate) * node_count)


def plot_subnetwork_metrics(
    subnetworks: Iterable[nx.Graph],
    *,
    ax=None,
    title: str | None = None,
    **scatter_kwargs,
):
    """Plot diversity coefficient against cascade index for each subnetwork.

    Returns the figure and axes so callers can further customize or save it.
    """
    subnetworks = list(subnetworks)
    diversity = [calculate_diversity_coefficient(graph) for graph in subnetworks]
    cascade = [calculate_cascade_index(graph) for graph in subnetworks]

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    ax.scatter(diversity, cascade, **scatter_kwargs)
    ax.set_xlabel("Diversity Coefficient")
    ax.set_ylabel("Cascade Index")
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.grid(linewidth=0.5)
    if title is not None:
        ax.set_title(title)
    return fig, ax
