from pathlib import Path
import re
import subprocess
import sys
import time
import pandas as pd

# FILE PATHS RELATIVE TO PHASE5 ROOT
phase5_dir = Path(__file__).resolve().parent
results_dir = phase5_dir / "Phase5_Results"
results_dir.mkdir(parents=True, exist_ok=True)

python_exe = sys.executable

# ALL 6 MODEL SCRIPTS (NON-PCA FIRST, THEN PCA)
scripts = [
    ("Linear Regression", "No PCA", phase5_dir / "Models" / "linear_regression.py"),
    ("Polynomial Regression", "No PCA", phase5_dir / "Models" / "polynomial_regression.py"),
    ("1D CNN", "No PCA", phase5_dir / "Models" / "cnn.py"),
    ("Linear Regression", "PCA", phase5_dir / "Models_PCA" / "linear_pca.py"),
    ("Polynomial Regression", "PCA", phase5_dir / "Models_PCA" / "polynomial_pca.py"),
    ("1D CNN", "PCA", phase5_dir / "Models_PCA" / "cnn_pca.py"),
]


def parse_regression_output(stdout_text, model_name, pca_label, wall_time):
    """Extract regression metrics from script stdout."""
    rows = []

    # Match tuning lines like: "Degree 2 -> Train R2: 0.8449 | Test R2: 0.4838 | Test MSE: 0.58"
    deg_pattern = re.compile(
        r"Degree\s+(\d+)\s*->\s*Train R2:\s*([-\d.]+)\s*\|\s*Test R2:\s*([-\d.]+)\s*\|\s*Test MSE:\s*([-\d.]+)"
    )
    for m in deg_pattern.finditer(stdout_text):
        rows.append({
            "task": "regression",
            "model": model_name,
            "pca": pca_label,
            "setting": f"degree={m.group(1)}",
            "train_r2": float(m.group(2)),
            "test_r2": float(m.group(3)),
            "test_mse": float(m.group(4)),
            "best_test_acc": None,
            "final_test_acc": None,
            "convergence_epoch": None,
            "runtime_sec": round(wall_time, 4),
        })

    if rows:
        return rows

    # Match single-fit lines like "Train R2: ..." / "Test R2 :" / "Test MSE:"
    tr_r2 = re.search(r"Train R2\s*:\s*([-\d.]+)", stdout_text)
    te_r2 = re.search(r"Test R2\s*:\s*([-\d.]+)", stdout_text)
    te_mse = re.search(r"Test MSE\s*:\s*([-\d.]+)", stdout_text)

    if te_r2 or te_mse:
        rows.append({
            "task": "regression",
            "model": model_name,
            "pca": pca_label,
            "setting": "default",
            "train_r2": float(tr_r2.group(1)) if tr_r2 else None,
            "test_r2": float(te_r2.group(1)) if te_r2 else None,
            "test_mse": float(te_mse.group(1)) if te_mse else None,
            "best_test_acc": None,
            "final_test_acc": None,
            "convergence_epoch": None,
            "runtime_sec": round(wall_time, 4),
        })

    return rows


def parse_cnn_output(stdout_text, pca_label, wall_time):
    """Extract CNN sweep metrics from script stdout."""
    rows = []
    current_sweep = "general"

    for line in stdout_text.splitlines():
        sweep_match = re.search(r"--- \[(?:No PCA|PCA)\] (.+?) ---", line)
        if sweep_match:
            current_sweep = sweep_match.group(1).strip()
            continue

        # Match lines like: "lr=0.01            | Best Test Acc: 0.852 | Final Test Acc: 0.778 | Convergence Epoch: 25"
        m = re.search(
            r"^\s*(\S+)\s*\|\s*Best Test Acc:\s*([-\d.]+)\s*\|\s*Final Test Acc:\s*([-\d.]+)\s*\|\s*Convergence Epoch:\s*(\d+)",
            line,
        )
        if m:
            rows.append({
                "task": "classification_3class",
                "model": "1D CNN",
                "pca": pca_label,
                "setting": f"{current_sweep} ({m.group(1)})",
                "train_r2": None,
                "test_r2": None,
                "test_mse": None,
                "best_test_acc": float(m.group(2)),
                "final_test_acc": float(m.group(3)),
                "convergence_epoch": int(m.group(4)),
                "runtime_sec": round(wall_time, 4),
            })

    return rows


def build_unified_report(df_all):
    """Build one combined results table first, followed by conclusions."""
    display_df = pd.DataFrame({
        "model": df_all["model"],
        "pca": df_all["pca"],
        "setting": df_all["setting"],
        "test_r2": df_all["test_r2"].map(lambda v: f"{v:.4f}" if pd.notna(v) else "-"),
        "test_mse": df_all["test_mse"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "-"),
        "best_acc": df_all["best_test_acc"].map(lambda v: f"{v:.3f}" if pd.notna(v) else "-"),
        "final_acc": df_all["final_test_acc"].map(lambda v: f"{v:.3f}" if pd.notna(v) else "-"),
        "conv_ep": df_all["convergence_epoch"].map(lambda v: f"{int(v)}" if pd.notna(v) else "-"),
        "time_s": df_all["runtime_sec"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "-"),
    })

    lines = []
    lines.append("=" * 96)
    lines.append("ALL PHASE 5 RESULTS (NO PCA & PCA)")
    lines.append("=" * 96)
    lines.append(display_df.to_string(index=False))

    lines.append("\n" + "-" * 96)
    lines.append("CONCLUSIONS")
    lines.append("-" * 96)

    reg_df = df_all[df_all["task"] == "regression"].dropna(subset=["test_r2"])
    if not reg_df.empty:
        best_reg = reg_df.loc[reg_df["test_r2"].idxmax()]
        lines.append(
            f"Conclusion (Regression): {best_reg['model']} [{best_reg['pca']}] ({best_reg['setting']}) "
            f"is the best model for continuous demand prediction (Test R2 = {best_reg['test_r2']:.4f}, Test MSE = {best_reg['test_mse']:.2f})."
        )

    cnn_df = df_all[df_all["task"] == "classification_3class"].dropna(subset=["best_test_acc"])
    if not cnn_df.empty:
        best_cnn = cnn_df.loc[cnn_df["best_test_acc"].idxmax()]
        lines.append(
            f"Conclusion (3-Class CNN): {best_cnn['model']} [{best_cnn['pca']}] ({best_cnn['setting']}) "
            f"is the best model for demand quantile classification (Best Test Acc = {best_cnn['best_test_acc']:.3f}, "
            f"Final Test Acc = {best_cnn['final_test_acc']:.3f}, Conv @ Epoch {int(best_cnn['convergence_epoch'])})."
        )

    lines.append("=" * 96)
    return "\n".join(lines)


def main():
    all_rows = []

    print("=" * 80)
    print("RUNNING ALL PHASE 5 MODELS (NON-PCA & PCA)")
    print("=" * 80)

    for model_name, pca_label, script_path in scripts:
        if not script_path.exists():
            print(f"\n[SKIP] Missing file: {script_path}")
            continue

        print(f"\n>>> Running {model_name} [{pca_label}]: {script_path.name}")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [python_exe, str(script_path)],
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - t0

        if proc.stdout:
            print(proc.stdout.strip())
        if proc.returncode != 0:
            print(f"[ERROR] {script_path.name} exited with code {proc.returncode}")
            if proc.stderr:
                print(proc.stderr.strip())
            continue

        if model_name == "1D CNN":
            parsed = parse_cnn_output(proc.stdout, pca_label, elapsed)
        else:
            parsed = parse_regression_output(proc.stdout, model_name, pca_label, elapsed)

        all_rows.extend(parsed)
        print(f"<<< Finished {script_path.name} in {elapsed:.2f}s ({len(parsed)} record(s) logged)")

    if not all_rows:
        print("\nNo results were parsed. Check script print outputs.")
        return

    df_all = pd.DataFrame(all_rows)
    master_csv = results_dir / "all_phase5_results.csv"
    report_txt = results_dir / "phase5_conclusion.txt"
    df_all.to_csv(master_csv, index=False)

    final_output = build_unified_report(df_all)
    report_txt.write_text(final_output, encoding="utf-8")
    print("\n" + final_output)
    print(f"\nSaved CSV : {master_csv}")
    print(f"Saved Text: {report_txt}")


if __name__ == "__main__":
    main()
