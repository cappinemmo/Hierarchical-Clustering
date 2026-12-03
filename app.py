import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.preprocessing import StandardScaler


# 1. App setup and available choices
st.set_page_config(
    page_title="Hierarchical Clustering",
    page_icon="🌳",
    layout="wide",
)

DATASET_LOADERS = {
    "Iris": load_iris,
    "Wine": load_wine,
    "Breast Cancer": load_breast_cancer,
    "Digits": load_digits,
}

DISTANCE_METRICS = {
    "Euclidean": "euclidean",
    "Manhattan": "cityblock",
    "Cosine": "cosine",
}


# 2. Load a dataset
@st.cache_data
def load_dataset(dataset_name):
    """Return feature values and their known target labels."""
    dataset = DATASET_LOADERS[dataset_name]()
    data = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    data["Actual Class"] = [dataset.target_names[i] for i in dataset.target]
    return data


# 3. Collect the user's choices
def show_sidebar():
    """Display navigation and clustering controls."""
    st.sidebar.title("Hierarchical Clustering")

    view = st.sidebar.radio(
        "View",
        ["Dendrogram", "Scatterplot", "Cluster Summary"],
    )
    st.sidebar.divider()

    dataset_name = st.sidebar.selectbox("Dataset", list(DATASET_LOADERS))
    data = load_dataset(dataset_name)

    linkage_method = st.sidebar.selectbox(
        "Linkage",
        ["single", "complete", "average"],
    )
    distance_name = st.sidebar.selectbox("Distance", list(DISTANCE_METRICS))
    number_clusters = st.sidebar.slider(
        "Clusters",
        min_value=2,
        max_value=10,
        value=3,
    )
    standardize = st.sidebar.checkbox("Standardize features")
    sample_size = st.sidebar.slider(
        "Observations",
        min_value=30,
        max_value=len(data),
        value=min(150, len(data)),
        step=10,
    )

    return (
        view,
        dataset_name,
        data,
        linkage_method,
        distance_name,
        number_clusters,
        standardize,
        sample_size,
    )


# 4. Prepare the feature matrix and calculate clusters
def prepare_sample(data, sample_size, standardize):
    """Choose observations and return their feature matrix for clustering."""
    feature_columns = [
        column for column in data.columns if column != "Actual Class"
    ]
    sample = data.sample(n=sample_size, random_state=42).reset_index(drop=True)
    features = sample[feature_columns].to_numpy()

    if standardize:
        features = StandardScaler().fit_transform(features)

    return sample, feature_columns, features


def calculate_clusters(features, linkage_method, distance_metric, number_clusters):
    """Build the hierarchy and assign each observation to a cluster."""
    hierarchy = linkage(
        features,
        method=linkage_method,
        metric=distance_metric,
        optimal_ordering=True,
    )
    cluster_labels = fcluster(
        hierarchy,
        t=number_clusters,
        criterion="maxclust",
    )
    return hierarchy, cluster_labels


# 5. Display the dendrogram
def show_dendrogram(hierarchy):
    """Draw the hierarchy's merge distances as a dendrogram."""
    tree = dendrogram(hierarchy, no_plot=True)
    figure = go.Figure()

    for x_values, y_values in zip(tree["icoord"], tree["dcoord"]):
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines",
                line=dict(width=1.5),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    figure.update_layout(
        height=650,
        xaxis_title="Observations",
        yaxis_title="Merge distance",
        showlegend=False,
    )
    figure.update_xaxes(showticklabels=False)
    st.plotly_chart(figure, use_container_width=True)


# 6. Display a two-feature scatterplot
def show_scatterplot(data, feature_columns):
    """Plot selected features and color each point by cluster or target."""
    first_column, second_column = st.columns(2)
    x_axis = first_column.selectbox("X axis", feature_columns, index=0)
    y_axis = second_column.selectbox(
        "Y axis",
        feature_columns,
        index=min(2, len(feature_columns) - 1),
    )
    color_by = st.selectbox("Color points by", ["Cluster", "Actual Class"])

    figure = px.scatter(
        data,
        x=x_axis,
        y=y_axis,
        color=color_by,
        hover_data=["Actual Class", "Cluster"],
    )
    figure.update_traces(marker=dict(size=9))
    figure.update_layout(height=650)
    st.plotly_chart(figure, use_container_width=True)


# 7. Summarize cluster agreement and feature averages
def make_cluster_agreement(data, target_names):
    """Compare each cluster with known targets and count each target."""
    target_counts = pd.crosstab(data["Cluster"], data["Actual Class"])
    target_counts = target_counts.reindex(columns=target_names, fill_value=0)
    cluster_sizes = target_counts.sum(axis=1)
    matching_counts = target_counts.max(axis=1)

    # Sort target counts within each cluster, highest first.
    target_count_text = target_counts.apply(
        lambda counts: "[" + ", ".join(
            f"{target}: {count}"
            for target, count in counts.sort_values(
                ascending=False,
                kind="stable",
            ).items()
        ) + "]",
        axis=1,
    )

    agreement = pd.DataFrame(
        {
            "Most common target": target_counts.idxmax(axis=1),
            "Size": cluster_sizes,
            "Matching targets (%)": (
                matching_counts / cluster_sizes * 100
            ).round(1),
            "Target counts": target_count_text,
        }
    )
    agreement.index.name = "Cluster"
    return agreement


def show_cluster_summary(data, feature_columns, target_names):
    """Display target agreement alongside average feature values."""
    agreement = make_cluster_agreement(data, target_names)
    feature_averages = data.groupby("Cluster")[feature_columns].mean().round(3)

    st.subheader("Cluster agreement")
    st.caption(
        "Matching targets are the most common actual class in each cluster. "
        "Target counts are listed together in brackets."
    )
    st.dataframe(agreement, use_container_width=True)

    st.subheader("Feature averages")
    st.dataframe(feature_averages, use_container_width=True)


# 8. Run the app: settings -> sample -> clusters -> selected view
def main():
    (
        view,
        dataset_name,
        data,
        linkage_method,
        distance_name,
        number_clusters,
        standardize,
        sample_size,
    ) = show_sidebar()

    sample, feature_columns, features = prepare_sample(
        data,
        sample_size,
        standardize,
    )
    hierarchy, cluster_labels = calculate_clusters(
        features,
        linkage_method,
        DISTANCE_METRICS[distance_name],
        number_clusters,
    )
    sample["Cluster"] = cluster_labels.astype(str)

    st.title(view)
    st.caption(
        f"{dataset_name} · {sample_size} observations · "
        f"{linkage_method.title()} linkage · {distance_name} distance"
    )

    if view == "Dendrogram":
        show_dendrogram(hierarchy)
    elif view == "Scatterplot":
        show_scatterplot(sample, feature_columns)
    else:
        show_cluster_summary(sample, feature_columns, data["Actual Class"].unique())


if __name__ == "__main__":
    main()
