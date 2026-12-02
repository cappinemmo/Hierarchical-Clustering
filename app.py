
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    load_iris,
    load_wine
)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import (
    linkage,
    dendrogram,
    fcluster
)

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Hierarchical Clustering Lab",
    page_icon="🌳",
    layout="wide"
)

st.title("🌳 Hierarchical Clustering Explorer")

st.markdown("""
Explore **Agglomerative Hierarchical Clustering**.

The program starts with every observation in its own cluster.
It then repeatedly merges the closest clusters until the
desired number of clusters remains.
""")

# -----------------------------------------
# LOAD DATASET
# -----------------------------------------

@st.cache_data
def load_dataset(dataset_name):
    loaders = {
        "Iris": load_iris,
        "Wine": load_wine,
        "Breast Cancer": load_breast_cancer,
        "Digits": load_digits
    }

    dataset = loaders[dataset_name]()
    df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    df["Actual Class"] = [
        dataset.target_names[i]
        for i in dataset.target
    ]
    return df

st.sidebar.subheader("Dataset")

dataset_name = st.sidebar.selectbox(
    "Choose a dataset",
    ["Iris", "Wine", "Breast Cancer", "Digits"]
)

df = load_dataset(dataset_name)
feature_columns = list(df.columns[:-1])
dataset_size = len(df)

# -----------------------------------------
# SIDEBAR SETTINGS
# -----------------------------------------

st.sidebar.header("Clustering Settings")

linkage_method = st.sidebar.selectbox(
    "Linkage Method",
    ["single", "complete", "average", "ward"],
    index=0
)

distance_metric = st.sidebar.selectbox(
    "Distance Metric",
    ["euclidean", "cityblock", "cosine", "chebyshev"],
    index=0
)

if linkage_method == "ward":
    distance_metric = "euclidean"
    st.sidebar.info(
        "Ward linkage requires Euclidean distance."
    )

number_clusters = st.sidebar.slider(
    "Final Number of Clusters",
    min_value=2,
    max_value=10,
    value=3
)

standardize = st.sidebar.checkbox(
    "Standardize Data",
    value=False
)

sample_size = st.sidebar.slider(
    "Number of Observations",
    min_value=30,
    max_value=dataset_size,
    value=min(150, dataset_size),
    step=10
)

st.sidebar.divider()

st.sidebar.subheader("Scatterplot Settings")

x_axis = st.sidebar.selectbox(
    "X Axis",
    feature_columns,
    index=0,
    key=f"x_axis_{dataset_name}"
)

y_axis = st.sidebar.selectbox(
    "Y Axis",
    feature_columns,
    index=min(2, len(feature_columns) - 1),
    key=f"y_axis_{dataset_name}"
)

color_choice = st.sidebar.radio(
    "Color Points By",
    ["Cluster", "Actual Class"]
)

# -----------------------------------------
# PREPARE DATA
# -----------------------------------------

# Reproducible sample
data = df.sample(
    n=sample_size,
    random_state=42
).reset_index(drop=True)

X_original = data[feature_columns].values

if standardize:
    X = StandardScaler().fit_transform(X_original)
else:
    X = X_original

# -----------------------------------------
# AGGLOMERATIVE CLUSTERING
# -----------------------------------------

Z = linkage(
    X,
    method=linkage_method,
    metric=distance_metric,
    optimal_ordering=True
)

cluster_labels = fcluster(
    Z,
    t=number_clusters,
    criterion="maxclust"
)

data["Cluster"] = cluster_labels.astype(str)

# -----------------------------------------
# TOP METRICS
# -----------------------------------------

c1, c2, c3, c4 = st.columns(4)

c1.metric("Observations", sample_size)
c2.metric("Clusters", number_clusters)
c3.metric("Linkage", linkage_method.title())
c4.metric("Distance", distance_metric.title())

# -----------------------------------------
# DENDROGRAM
# -----------------------------------------

st.header("1. Dendrogram")

st.markdown("""
The dendrogram shows the order in which clusters are merged.

- Each leaf represents one observation.
- Each horizontal connection represents a merge.
- The height of a merge represents the distance between
  the two clusters being combined.
- Large vertical gaps can suggest natural places to cut
  the hierarchy.
""")

dendro = dendrogram(
    Z,
    no_plot=True
)

fig_dendro = go.Figure()

for x_values, y_values in zip(
    dendro["icoord"],
    dendro["dcoord"]
):

    fig_dendro.add_trace(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines",
            line=dict(width=1.5),
            showlegend=False,
            hoverinfo="skip"
        )
    )

fig_dendro.update_layout(
    height=600,
    xaxis_title="Observations",
    yaxis_title="Merge Distance",
    title="Agglomerative Clustering Dendrogram",
    showlegend=False
)

fig_dendro.update_xaxes(
    showticklabels=False
)

st.plotly_chart(
    fig_dendro,
    use_container_width=True
)

# -----------------------------------------
# SCATTERPLOT
# -----------------------------------------

st.header("2. Cluster Visualization")

st.markdown("""
Each point represents one observation.

The colors represent either the clusters generated by
the algorithm or the dataset's actual class.
""")

if color_choice == "Cluster":
    color_column = "Cluster"
else:
    color_column = "Actual Class"

fig_scatter = px.scatter(
    data,
    x=x_axis,
    y=y_axis,
    color=color_column,
    hover_data=["Actual Class", "Cluster"],
    title="Hierarchical Clustering Results"
)

fig_scatter.update_traces(
    marker=dict(size=11)
)

fig_scatter.update_layout(
    height=600
)

st.plotly_chart(
    fig_scatter,
    use_container_width=True
)

# -----------------------------------------
# CLUSTER INFORMATION
# -----------------------------------------

st.header("3. Cluster Statistics")

summary = data.groupby("Cluster")[feature_columns].mean()

st.dataframe(
    summary.round(3),
    use_container_width=True
)

# -----------------------------------------
# CLASS AGREEMENT BY CLUSTER
# -----------------------------------------

st.header("4. Class Agreement by Cluster")

st.markdown("""
This compares each cluster with the dataset's known class labels.
The most common class in a cluster is treated as the matching class;
observations with other labels are shown as different. This is a
per-cluster agreement measure, not classification accuracy.
""")

class_counts = pd.crosstab(
    data["Cluster"],
    data["Actual Class"]
)
cluster_sizes = class_counts.sum(axis=1)
matching_counts = class_counts.max(axis=1)
different_counts = cluster_sizes - matching_counts

agreement = pd.DataFrame({
    "Observations": cluster_sizes,
    "Most Common Class": class_counts.idxmax(axis=1),
    "Matching": matching_counts,
    "Different": different_counts,
    "Match %": (matching_counts / cluster_sizes * 100).round(1),
    "Different %": (different_counts / cluster_sizes * 100).round(1),
    "Class Breakdown": class_counts.apply(
        lambda counts: ", ".join(
            f"{class_name}: {count}"
            for class_name, count in counts.items()
            if count > 0
        ),
        axis=1
    )
})

st.dataframe(
    agreement,
    use_container_width=True
)

# -----------------------------------------
# SILHOUETTE SCORE
# -----------------------------------------

st.header("5. Clustering Quality")

score = silhouette_score(
    X,
    cluster_labels,
    metric=distance_metric
)

st.metric(
    "Silhouette Score",
    round(score, 4)
)

st.markdown("""
The silhouette score measures how well-separated the
clusters are.

- Near **1**: Observations are well matched to their clusters.
- Near **0**: Clusters overlap.
- Below **0**: Some observations may be assigned to the wrong cluster.

This is one way to evaluate clustering, but it does not
necessarily identify the most meaningful grouping.
""")

# -----------------------------------------
# MERGE HISTORY
# -----------------------------------------

st.header("6. Agglomerative Merge History")

st.markdown("""
Every row represents one merge in the algorithm.

Initially there are N individual clusters.
After each merge, the number of clusters decreases by one.
""")

merge_history = pd.DataFrame(
    Z,
    columns=[
        "Left Cluster",
        "Right Cluster",
        "Merge Distance",
        "Observations Combined"
    ]
)

merge_history.index += 1

merge_history.index.name = "Merge Number"

st.dataframe(
    merge_history.round(4),
    use_container_width=True
)

# -----------------------------------------
# LINKAGE EXPLANATIONS
# -----------------------------------------

st.header("7. Understanding Linkage Methods")

explanations = {
    "single": """
    **Single Linkage**

    Measures the distance between two clusters using
    their closest pair of observations.

    This can produce long, chain-like clusters.
    """,

    "complete": """
    **Complete Linkage**

    Measures the distance between two clusters using
    their farthest pair of observations.

    This tends to produce compact clusters.
    """,

    "average": """
    **Average Linkage**

    Measures the average distance between every
    observation in one cluster and every observation
    in the other cluster.
    """,

    "ward": """
    **Ward Linkage**

    Merges the two clusters that produce the smallest
    increase in within-cluster variance.

    Ward linkage requires Euclidean distance.
    """
}

st.info(explanations[linkage_method])

# -----------------------------------------
# DATASET INFORMATION
# -----------------------------------------

with st.expander("About the Dataset"):
    actual_loaders = {
        "Iris": load_iris,
        "Wine": load_wine,
        "Breast Cancer": load_breast_cancer,
        "Digits": load_digits
    }
    source = actual_loaders[dataset_name]()
    class_names = ", ".join(str(name) for name in source.target_names)

    st.markdown(f"""
    This project uses the **{dataset_name} Dataset**.

    It contains {len(df)} observations with {len(feature_columns)} numeric features.
    The classes are: {class_names}.

    The clustering algorithm does NOT use the class labels.
    They are included only to compare the algorithm's
    results against the known classifications.

    Dataset provided by scikit-learn.
    """)
