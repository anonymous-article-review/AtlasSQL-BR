from sklearn.feature_extraction.text import TfidfVectorizer
from utils import GeoDataset
from polars import LazyFrame, DataFrame
from scipy.sparse import save_npz
from utils import PROJECT_ROOT
from absl import app


def get_tfidf_matrix(dataframe: DataFrame) -> tuple:
    corpus = dataframe['question'].to_list()

    vectorizer = TfidfVectorizer()
    sparse_matrix = vectorizer.fit_transform(corpus)
    features = vectorizer.get_feature_names_out()

    return sparse_matrix, features

def main(argv):
    dataset_loader = GeoDataset()
    dataframe = dataset_loader.get_dataset(base_dataset=True)
    sparse_matrix, features = get_tfidf_matrix(dataframe)
    df_features = DataFrame({'features': features})

    df_features.write_parquet(f"{PROJECT_ROOT}/data/features.parquet")
    save_npz(f"{PROJECT_ROOT}/data/sparse_matrix.npz", sparse_matrix)


if __name__ == '__main__':
  app.run(main)