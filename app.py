import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster


st.set_page_config(
    page_title="Hierarchical Clustering",
    page_icon="🌳",
    layout="wide",
)


@st.cache_data
def load_dataset(dataset_name):
    loaders = {
        "Iris": load_iris,
        "Wine": load_wine,
        "Breast Cancer": load_breast_cancer,
        "Digits": load_digits,
    }

    dataset = loaders[dataset_name]()
    data = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    data["Actual Class"] = [dataset.target_names[i] for i in dataset.target]
    return data


st.sidebar.title("Hierarchical Clustering")

view = st.sidebar.radio(
    "View",
    ["Dendrogram", "Scatterplot", "Cluster Summary"],
)

st.sidebar.divider()
dataset_name = st.sidebar.selectbox(
    "Dataset",
    ["Iris", "Wine", "Breast Cancer", "Digits"],
)
df = load_dataset(dataset_name)
feature_columns = list(df.columns[:-1])

linkage_method = st.sidebar.selectbox(
    "Linkage",
    ["single", "complete", "average"],
)
distance_name = st.sidebar.selectbox(
    "Distance",
    ["Euclidean", "Manhattan", "Cosine"],
)
distance_metric = {
    "Euclidean": "euclidean",
    "Manhattan": "cityblock",
    "Cosine": "cosine",
}[distance_name]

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
    max_value=len(df),
    value=min(150, len(df)),
    step=10,
)

data = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
X_original = data[feature_columns].to_numpy()
X = StandardScaler().fit_transform(X_original) if standardize else X_original

Z = linkage(
    X,
    method=linkage_method,
    metric=distance_metric,
    optimal_ordering=True,
)
cluster_labels = fcluster(Z, t=number_clusters, criterion="maxclust")
data["Cluster"] = cluster_labels.astype(str)

st.title(view)
st.caption(
    f"{dataset_name} · {sample_size} observations · "
    f"{linkage_method.title()} linkage · {distance_name} distance"
)

if view == "Dendrogram":
    dendro = dendrogram(Z, no_plot=True)
    fig = go.Figure()
    for x_values, y_values in zip(dendro["icoord"], dendro["dcoord"]):
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines",
                line=dict(width=1.5),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.update_layout(
        height=650,
        xaxis_title="Observations",
        yaxis_title="Merge distance",
        showlegend=False,
    )
    fig.update_xaxes(showticklabels=False)
    st.plotly_chart(fig, use_container_width=True)

elif view == "Scatterplot":
    col1, col2 = st.columns(2)
    x_axis = col1.selectbox("X axis", feature_columns, index=0)
    y_axis = col2.selectbox(
        "Y axis",
        feature_columns,
        index=min(2, len(feature_columns) - 1),
    )
    color_by = st.selectbox("Color points by", ["Cluster", "Actual Class"])
    fig = px.scatter(
        data,
        x=x_axis,
        y=y_axis,
        color=color_by,
        hover_data=["Actual Class", "Cluster"],
    )
    fig.update_traces(marker=dict(size=9))
    fig.update_layout(height=650)
    st.plotly_chart(fig, use_container_width=True)

elif view == "Cluster Summary":
    target_names = df["Actual Class"].unique()
    target_counts = pd.crosstab(data["Cluster"], data["Actual Class"])
    target_counts = target_counts.reindex(columns=target_names, fill_value=0)
    cluster_sizes = target_counts.sum(axis=1)
    matching_counts = target_counts.max(axis=1)
    target_count_text = target_counts.apply(
        lambda counts: "[" + ", ".join(
            f"{target}: {count}"
            for target, count in counts.sort_values(
                ascending=False, kind="stable"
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

    means = data.groupby("Cluster")[feature_columns].mean().round(3)
    st.subheader("Cluster agreement")
    st.caption(
        "Matching targets are the most common actual class in each cluster. "
        "Target counts are listed together in brackets."
    )
    st.dataframe(agreement, use_container_width=True)
    st.subheader("Feature averages")
    st.dataframe(means, use_container_width=True)
