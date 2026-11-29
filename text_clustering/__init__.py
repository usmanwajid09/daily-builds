"""Document clustering: TF-IDF vectors + k-means, cluster keywords,
cohesion and silhouette reporting."""

from text_clustering.text_clustering import TextClusterer, cluster_documents

__all__ = ["TextClusterer", "cluster_documents"]
