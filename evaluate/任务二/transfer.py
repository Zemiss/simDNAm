"""以等量真实或合成细胞训练类型分类器，统一在真实留出集上测试。"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier

from data.evaluation import dense_block, read_labels
from evaluate.runtime import evaluation_main
from evaluate.任务二.evaluate import NEIGHBORS, fit_pca, observed_moments, scaled_features, select_training_regions


REAL_TRAINING = "真实训练等量抽样"


def evaluate(datasets, rows, methods, natural_count, output, config, region_path=None):
    reference = datasets["训练参照"]
    heldout = datasets["真实数据"]
    if reference is heldout or len(reference.obs_names.intersection(heldout.obs_names)):
        raise ValueError("需要细胞独立的真实训练与留出数据")
    if REAL_TRAINING in methods:
        raise ValueError(f"合成方法名不能使用 {REAL_TRAINING}")

    training = {REAL_TRAINING: "训练参照", **{method: method for method in methods}}
    target_labels = read_labels(heldout, rows["真实数据"])
    classes = np.unique(target_labels)
    if len(classes) < 2:
        raise ValueError("细胞类型迁移评估至少需要两个留出亚类")
    labels = {name: read_labels(datasets[key], rows[key]) for name, key in training.items()}
    quotas = {label: min(int(np.sum(values == label)) for values in labels.values()) for label in classes}
    if min(quotas.values()) < 1:
        raise ValueError("各训练来源须覆盖真实留出中的所有亚类")

    seed = config["seed"]
    train_rows = rows["训练参照"]
    selected = select_training_regions(reference, train_rows, natural_count, config.get("clustering_regions", 10000))
    real_train_values = dense_block(reference, train_rows, selected)
    _, _, variance = observed_moments(real_train_values)
    center = np.nanmedian(np.where(np.isfinite(real_train_values), real_train_values, np.nan), axis=0)
    scale = np.sqrt(variance)
    real_train_features = scaled_features(real_train_values, center, scale)
    pca = fit_pca(real_train_features, seed)
    embedding = {REAL_TRAINING: pca.transform(real_train_features)}
    target = pca.transform(scaled_features(dense_block(heldout, rows["真实数据"], selected), center, scale))
    for method in methods:
        values = dense_block(datasets[method], rows[method], selected)
        embedding[method] = pca.transform(scaled_features(values, center, scale))

    scores, by_subclass, predictions, members = [], [], [], []
    seeds = [seed, seed + 1, seed + 2]
    neighbors = min(NEIGHBORS, sum(quotas.values()))
    for repeat in seeds:
        for name, key in training.items():
            rng = np.random.default_rng(repeat)
            fitted = np.concatenate([rng.choice(np.flatnonzero(labels[name] == label), quota, replace=False)
                                     for label, quota in quotas.items()])
            classifier = KNeighborsClassifier(n_neighbors=neighbors, weights="distance")
            classifier.fit(embedding[name][fitted], labels[name][fitted])
            predicted = classifier.predict(target)
            f1 = f1_score(target_labels, predicted, labels=classes, average=None, zero_division=0)
            context = {"方法": name, "种子": repeat}
            scores.append({**context, "宏平均F1": float(f1.mean())})
            by_subclass.append(pd.DataFrame({**context, "Subclass": classes, "F1": f1}))
            members.append(pd.DataFrame({**context, "细胞ID": datasets[key].obs_names[rows[key][fitted]],
                                         "Subclass": labels[name][fitted]}))
            predictions.append(pd.DataFrame({**context, "细胞ID": heldout.obs_names[rows["真实数据"]],
                                             "Subclass": target_labels, "预测Subclass": predicted}))

    repeats = pd.DataFrame(scores)
    summary = repeats.groupby("方法", sort=False, as_index=False)["宏平均F1"].mean()
    pd.DataFrame({"区域": reference.var_names[selected]}).to_csv(output / "训练参照区域.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    repeats.to_csv(output / "逐种子指标.csv", index=False)
    pd.concat(by_subclass, ignore_index=True).to_csv(output / "逐亚类指标.csv", index=False)
    pd.concat(members, ignore_index=True).to_csv(output / "分类器训练细胞.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "真实留出预测.csv", index=False)
    return summary, {
        "配对训练配额": quotas, "重复抽样种子": seeds, "每次训练细胞数": sum(quotas.values()),
        "评估设计": "共同的真实训练参照选区、缩放和 PCA；等量真实或合成细胞拟合分类器；只预测真实留出",
        "PCA维数": pca.n_components_, "近邻数": neighbors,
    }


if __name__ == "__main__":
    evaluation_main("cell_type_transfer", evaluate)
