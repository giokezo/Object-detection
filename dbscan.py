import numpy as np

def euclidean_distance(point1, point2):
    return np.sqrt(np.sum((point1 - point2) ** 2))

def region_query(data, point_idx, eps):
    neighbors = []
    for i in range(len(data)):
        if euclidean_distance(data[point_idx], data[i]) < eps:
            neighbors.append(i)
    return neighbors

def expand_cluster(data, labels, point_idx, cluster_id, eps, min_pts):
    neighbors = region_query(data, point_idx, eps)
    if len(neighbors) < min_pts:
        labels[point_idx] = -1  # Mark as noise
        return False
    else:
        labels[point_idx] = cluster_id
        i = 0
        while i < len(neighbors):
            neighbor_idx = neighbors[i]
            if labels[neighbor_idx] == 0:  # If unvisited
                labels[neighbor_idx] = cluster_id
                new_neighbors = region_query(data, neighbor_idx, eps)
                if len(new_neighbors) >= min_pts:
                    neighbors.extend(new_neighbors)
            elif labels[neighbor_idx] == -1:  # Noise becomes part of the cluster
                labels[neighbor_idx] = cluster_id
            i += 1
        return True

def dbscan(data, eps, min_pts):
    cluster_id = 0
    labels = [0] * len(data)  # 0 means unvisited, -1 means noise

    for point_idx in range(len(data)):
        if labels[point_idx] == 0:  # Unvisited point
            if expand_cluster(data, labels, point_idx, cluster_id + 1, eps, min_pts):
                cluster_id += 1
    return labels