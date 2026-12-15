import argparse

import numpy as np
import pandas as pd


def evaluate_coverage(df_estimation, reference_coverage_csv):
    df_reference = pd.read_csv(reference_coverage_csv)
    df_estimation["class_name"] = df_estimation["class_name"].astype(int)
    df_reference["VALUE"] = df_reference["VALUE"].astype(int)
    df_estimation_reference = pd.merge(
        df_estimation, df_reference, left_on="class_name", right_on="VALUE"
    )

    df_estimation_reference["abs_error"] = (
        df_estimation_reference["total_area_m2"] - df_estimation_reference["AREA"]
    ).abs()
    df_estimation_reference["ape_percent"] = np.where(
        df_estimation_reference["AREA"] > 0,
        (df_estimation_reference["abs_error"] / df_estimation_reference["AREA"]) * 100,
        np.nan,
    )
    evaluation_df_result = df_estimation_reference[
        ["class_name", "total_area_m2", "AREA", "abs_error", "ape_percent"]
    ]
    print(evaluation_df_result)

    macro_mae = df_estimation_reference["abs_error"].mean()
    wmape = (
        df_estimation_reference["abs_error"].sum()
        / df_estimation_reference["AREA"].sum()
    ) * 100

    return wmape, macro_mae, evaluation_df_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_classes", type=int, default=6)
    parser.add_argument("-ref_coverage_csv_file")
    parser.add_argument("-pred_coverage_csv_file")

    args = parser.parse_args()

    n_classes = args.n_classes
    reference_coverage_csv = args.ref_coverage_csv_file
    df_estimation = pd.read_csv(args.pred_coverage_csv_file)

    evaluate_coverage(
        n_classes,
        df_estimation,
        reference_coverage_csv,
    )
