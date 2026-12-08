"""Bandingkan kandidat penurunan MAPE pada segmen rumah sampai Rp4 miliar."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from house_price.config import FITUR_FINAL, RANDOM_STATE
from house_price.data.cleaning import clean_listings
from house_price.data.parsing import load_raw_data, parse_and_normalize
from house_price.features.preprocessing import (
    build_feature_matrix,
    encode_wilayah,
    impute_missing_from_train,
    run_preprocessing_pipeline,
    split_train_test,
)
from house_price.models.evaluate import compute_regression_metrics, evaluate_by_wilayah
from house_price.models.train import train_final_model


AREA_KEYS = ["wilayah_model", "area"]
SPEC_FEATURES = ["kamar_tidur", "carport", "carport_kosong"]
DERIVED_FEATURES = ["log_rasio", "log_ruang", "log_luas_per_ruang", "kamar_missing"]
ENSEMBLE_MODEL = "Extra Trees + HistGradientBoosting + listing pembanding"
EXTRA_TREES_MODEL = "Extra Trees + rasio + efek area"


def area_residual(reference: pd.DataFrame, query: pd.DataFrame) -> np.ndarray:
    """Estimasi efek area pada log harga setelah mengontrol luas tanah dan bangunan."""
    size_features = ["luas_tanah", "luas_bangunan"]
    size = np.log10(reference[size_features])
    log_price = np.log10(reference["harga"])
    residual = log_price - Ridge(alpha=1).fit(size, log_price).predict(size)
    by_area = reference.assign(residual=residual).groupby(AREA_KEYS)["residual"].agg(["sum", "size"])
    effect = by_area["sum"] / (by_area["size"] + 12)
    return effect.reindex(pd.MultiIndex.from_frame(query[AREA_KEYS])).fillna(0).to_numpy()


def feature_matrices(train: pd.DataFrame, query: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_imputed, query_imputed, _ = impute_missing_from_train(train, query)
    regions = sorted(train_imputed["wilayah_model"].unique())
    counts = train.groupby(AREA_KEYS).size()
    areas = counts[counts >= 4].index
    matrices = []
    for raw, imputed in ((train, train_imputed), (query, query_imputed)):
        features = encode_wilayah(build_feature_matrix(imputed), regions)
        for region, area in areas:
            match = (raw["wilayah_model"] == region) & (raw["area"] == area)
            features[f"area:{region}:{area}"] = match.astype(int)
        features["log_rasio"] = features["log_luas_bangunan"] - features["log_luas_tanah"]
        features["log_ruang"] = np.log10(1 + features["kamar_tidur"] + features["kamar_mandi"])
        features["log_luas_per_ruang"] = features["log_luas_bangunan"] - features["log_ruang"]
        features["kamar_missing"] = raw["kamar_tidur"].isna().astype(int)
        matrices.append(features)

    # Setiap baris latih menerima statistik dari grup judul lain.
    train_effect = np.empty(len(train))
    for ref_idx, effect_idx in GroupKFold(4).split(train, groups=train["deskripsi"].str.lower()):
        train_effect[effect_idx] = area_residual(train.iloc[ref_idx], train.iloc[effect_idx])
    train_features, query_features = matrices
    train_features["geo_residual"] = train_effect
    query_features["geo_residual"] = area_residual(train, query)
    return train_features, query_features


def comparable_prices(
    train: pd.DataFrame, query_rows: pd.DataFrame, features: pd.DataFrame, query: pd.DataFrame,
) -> np.ndarray:
    """Perkirakan harga dari delapan listing latih dengan spesifikasi dan lokasi serupa."""
    columns = [
        "log_luas_bangunan", "log_luas_tanah", "log_rasio", "kamar_tidur",
        "kamar_mandi", "carport", "geo_residual",
    ]
    scale = np.array([1.5, 1.8, 0.15, 0.035, 0.07, 0.025, 1.0])
    query_values = query[columns].to_numpy(dtype=float)[:, None, :]
    train_values = features[columns].to_numpy(dtype=float)[None, :, :]
    distance = (((query_values - train_values) * scale) ** 2).sum(axis=2)
    different_area = query_rows["area"].to_numpy()[:, None] != train["area"].to_numpy()
    different_region = (
        query_rows["wilayah_model"].to_numpy()[:, None] != train["wilayah_model"].to_numpy()
    )
    distance += different_area * 0.22**2 + different_region * (0.22 * 1.4)**2
    count = min(8, len(train))
    nearest = np.argpartition(distance, count - 1, axis=1)[:, :count]
    nearest_distance = np.take_along_axis(distance, nearest, axis=1)
    price = train["harga"].to_numpy()[nearest]
    weights = 1 / ((nearest_distance + 0.015**2) ** 0.8 * (price / 1e9) ** 0.85)
    return np.exp(np.average(np.log(price), axis=1, weights=weights))


def candidate_predictions(
    name: str, features: pd.DataFrame, query: pd.DataFrame,
    train: pd.DataFrame, query_rows: pd.DataFrame,
) -> np.ndarray:
    price = train["harga"]
    area_columns = [column for column in features if column.startswith("area:")]
    if name == "Random Forest + area":
        columns = FITUR_FINAL + area_columns
        model = train_final_model(features[columns], np.log10(price))
        return model.predict(query[columns])

    specs = FITUR_FINAL + SPEC_FEATURES + area_columns
    without_one_hot = [column for column in features if not column.startswith("area:")]
    columns, trees, max_features, weight_power, target_scale = {
        "Extra Trees + area": (specs, 250, 0.8, 0.6, 1),
        "Extra Trees + rasio + area": (specs + DERIVED_FEATURES, 350, 0.55, 0.85, 1e9),
        EXTRA_TREES_MODEL: (without_one_hot, 350, 0.85, 1.15, 1e9),
        "Extra Trees + rasio + area + efek area": (list(features), 350, 0.65, 0.8, 1e9),
        ENSEMBLE_MODEL: (without_one_hot, 350, 1.0, 1.35, 1e9),
    }[name]

    model = ExtraTreesRegressor(
        criterion="absolute_error" if name == ENSEMBLE_MODEL else "squared_error",
        n_estimators=trees, min_samples_leaf=2, max_features=max_features,
        random_state=RANDOM_STATE, n_jobs=4,
    )
    price_billions = price / 1e9
    target = np.log10(price / target_scale)
    model.fit(features[columns], target, sample_weight=price_billions ** -weight_power)
    prediction = model.predict(query[columns]) + np.log10(target_scale)
    if name == ENSEMBLE_MODEL:
        booster = HistGradientBoostingRegressor(
            max_iter=170, max_leaf_nodes=16, min_samples_leaf=10,
            learning_rate=0.05, random_state=RANDOM_STATE,
        )
        with threadpool_limits(limits=2):
            booster.fit(features[columns], target, sample_weight=price_billions ** -1.2)
            boosted = 1e9 * 10**booster.predict(query[columns])
        comparable = comparable_prices(train, query_rows, features, query)
        return np.log10(0.55 * 10**prediction + 0.25 * boosted + 0.20 * comparable)
    return prediction


def main() -> None:
    clean, _ = clean_listings(parse_and_normalize(load_raw_data()))
    train, test = split_train_test(clean)
    print(f"Listing latih: {len(train)} | Listing uji: {len(test)}", flush=True)
    names = [
        "Random Forest (baseline)",
        "Random Forest + area",
        "Extra Trees + area",
        "Extra Trees + rasio + area",
        EXTRA_TREES_MODEL,
        "Extra Trees + rasio + area + efek area",
        ENSEMBLE_MODEL,
    ]
    predictions = {name: np.empty(len(train)) for name in names}
    groups = train["deskripsi"].str.lower()
    assert set(groups).isdisjoint(test["deskripsi"].str.lower())
    for train_idx, validation_idx in GroupKFold(5).split(train, groups=groups):
        fold_train = train.iloc[train_idx]
        fold_validation = train.iloc[validation_idx]
        features, validation = feature_matrices(fold_train, fold_validation)
        price = fold_train["harga"]
        baseline = train_final_model(features[FITUR_FINAL], np.log10(price))
        predictions[names[0]][validation_idx] = baseline.predict(validation[FITUR_FINAL])
        for name in names[1:]:
            predictions[name][validation_idx] = candidate_predictions(
                name, features, validation, fold_train, fold_validation,
            )

    scores = {
        name: compute_regression_metrics(np.log10(train["harga"]), prediction)["mape"]
        for name, prediction in predictions.items()
    }
    for name, mape in sorted(scores.items(), key=lambda result: result[1]):
        print(f"CV {mape:.4f}%  {name}", flush=True)

    prep = run_preprocessing_pipeline(clean)
    assert test.index.equals(prep.test_df.index)
    baseline = train_final_model(prep.X_train_final, prep.y_train)
    baseline_pred = baseline.predict(prep.X_test_final)
    winner = min(scores, key=scores.__getitem__)
    print(f"Kandidat terpilih berdasarkan CV: {winner}", flush=True)
    features, test_features = feature_matrices(train, test)
    for name in dict.fromkeys((names[0], EXTRA_TREES_MODEL, winner)):
        prediction = (
            baseline_pred if name == names[0]
            else candidate_predictions(name, features, test_features, train, test)
        )
        metrics = compute_regression_metrics(prep.y_test, prediction)
        print(
            f"MAPE uji {name}: {metrics['mape']:.4f}% | "
            f"MdAPE: {metrics['mdape']:.4f}% | R² (log10): {metrics['r2']:.4f}",
            flush=True,
        )
        if name == winner:
            print(evaluate_by_wilayah(test, metrics["y_pred_rupiah"]).to_string(index=False))


if __name__ == "__main__":
    main()
