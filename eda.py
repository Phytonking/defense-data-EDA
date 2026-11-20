"""Create descriptive summaries, figures, and the EDA PDF for the project."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
import statsmodels.formula.api as smf

import data as load_data


OUT = Path("eda_output")
SUMMARY_COLUMNS = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]


def describe_table(df: pd.DataFrame, name: str, cols: list[str]) -> None:
    """Print dimensions, missingness, numeric summaries, and minima."""
    numeric_cols = [column for column in cols if column in df.columns]
    print(f"\n{name}: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Missing values by column:\n", df.isna().sum().to_string())
    if numeric_cols:
        print("Summary statistics:\n", df[numeric_cols].describe().to_string())
        print("Minimum values:\n", df[numeric_cols].min().to_string())
    categorical_cols = [column for column in cols
                        if column in df.columns and column not in numeric_cols]
    for column in categorical_cols:
        print(
            f"\n{column} value counts:\n{
                df[column].value_counts(
                    dropna=False).to_string()}")


def top5_share(table_a: pd.DataFrame) -> float:
    """Return top-five states' share of national FY2023 DoD obligations."""
    if "amount" not in table_a.columns:
        raise ValueError("table_a must include an amount column")
    sector_columns = [column for column in table_a
                      if str(column).isdigit() and len(str(column)) == 2]
    if sector_columns:
        # Table A has only the top ten states, so fetch the nationwide
        # denominator rather than treating its subtotal as the country total.
        national_total = load_data.fetch_dod_by_state(2023)["amount"].sum()
    else:
        national_total = table_a["amount"].sum()
    if national_total == 0:
        return float("nan")
    return float(
        table_a.nlargest(
            5,
            "amount")["amount"].sum() /
        national_total)


def plot_q1(table_a: pd.DataFrame) -> None:
    """Save top-ten obligations and stacked sector-share charts as PNGs."""
    OUT.mkdir(exist_ok=True)
    ranked = table_a.sort_values("amount", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(ranked["state_code"], ranked["amount"] / 1e9, color="#245b8f")
    ax.set(title="FY2023 DoD Contract Obligations: Top 10 States",
           xlabel="State", ylabel="Obligations ($ billions)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(OUT / "q1_top10_states.png", dpi=180)
    plt.close(fig)

    sectors = [column for column in ranked
               if str(column).isdigit() and len(str(column)) == 2]
    fig, ax = plt.subplots(figsize=(11, 6))
    if sectors:
        amounts = ranked.set_index("state_code")[sectors]
        leading = amounts.sum().nlargest(5).index.tolist()
        amounts["Other sectors"] = amounts.drop(columns=leading).sum(axis=1)
        amounts = amounts[leading + ["Other sectors"]]
        shares = amounts.div(
            amounts.sum(
                axis=1).replace(
                0,
                pd.NA),
            axis=0) * 100
        shares.plot(kind="bar", stacked=True, ax=ax, colormap="tab20")
        ax.legend(title="NAICS sector", bbox_to_anchor=(.5, -.22),
                  loc="upper center", ncol=3)
    ax.set(title="NAICS Sector Shares Within the Top 10 States",
           xlabel="State", ylabel="Share of state obligations (%)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(rect=(0, .12, 1, 1))
    fig.savefig(OUT / "q1_sector_shares.png", dpi=180)
    plt.close(fig)


def check_q2_assumptions(table_b: pd.DataFrame) -> None:
    """Fit income model and create predictor, residual, and Q-Q diagnostics."""
    required = [
        "median_household_income",
        "dod_per_capita",
        "bachelors_or_higher_pct"]
    data = table_b.dropna(subset=required).copy()
    positive_spending = data["dod_per_capita"].where(
        data["dod_per_capita"] > 0)
    data["log_spend_pc"] = positive_spending.map(
        lambda value: __import__("math").log(value)
        if pd.notna(value) else float("nan"))
    spend = "log_spend_pc" if data["dod_per_capita"].skew(
    ) > 1 and data["log_spend_pc"].notna().all() else "dod_per_capita"
    print("Q2 predictor correlation:\n",
          data[["dod_per_capita", "bachelors_or_higher_pct"]].corr())
    model = smf.ols(
        f"median_household_income ~ {spend} + bachelors_or_higher_pct",
        data=data).fit()
    print("Q2 model:\n", model.summary())
    print(f"Q2 DoD spending coefficient ({spend}): {model.params[spend]:.4g}; "
          f"p={model.pvalues[spend]:.4g}; R-squared={model.rsquared:.4f}")
    without_outliers = data[~data["state_code"].isin(["VA", "MD"])]
    reduced = smf.ols(
        f"median_household_income ~ {spend} + bachelors_or_higher_pct",
        data=without_outliers).fit()
    print(
        "Q2 excluding VA/MD (DC excluded): "
        f"coefficient={reduced.params[spend]:.4g}, "
        f"p={reduced.pvalues[spend]:.4g}, "
        f"R-squared={reduced.rsquared:.4f}")

    OUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    for state, group in data.groupby(
            data["state_code"].isin(["VA", "MD", "DC"])):
        ax.scatter(group["dod_per_capita"], group["median_household_income"],
                   label="VA / MD / DC" if state else "Other states")
    for _, row in data[data["state_code"].isin(["VA", "MD", "DC"])].iterrows():
        ax.annotate(
            row["state_code"],
            (row["dod_per_capita"],
             row["median_household_income"]))
    ax.set(
        title="Household Income vs. DoD Obligations per Capita",
        xlabel="DoD obligations per capita ($)",
        ylabel="Median household income ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "q2_income_spending_scatter.png", dpi=180)
    plt.close(fig)
    _plot_model_diagnostics(model, "q2")


def _plot_model_diagnostics(model, prefix: str) -> None:
    """Save residual-versus-fitted and normal Q-Q diagnostics."""
    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].scatter(model.fittedvalues, model.resid, alpha=.8)
    axes[0].axhline(0, color="black", linewidth=.8)
    axes[0].set(
        title="Residuals vs fitted",
        xlabel="Fitted values",
        ylabel="Residual")
    import statsmodels.api as sm
    sm.qqplot(model.resid, line="45", ax=axes[1])
    axes[1].set_title("Residual normal Q-Q plot")
    fig.tight_layout()
    fig.savefig(OUT / f"{prefix}_diagnostics.png", dpi=180)
    plt.close(fig)


def check_q3_assumptions(table_c: pd.DataFrame) -> None:
    """Fit Q3 OLS and plot change relationship and residual normality."""
    required = ["pct_change_pc_spend", "unemp_change_pp", "state_code"]
    data = table_c.dropna(subset=required).copy()
    # Extreme percentage changes can result from a small FY2015 base;
    # label the five largest absolute changes for inspection, not automatic
    # removal.
    model = smf.ols("unemp_change_pp ~ pct_change_pc_spend", data=data).fit()
    print("Q3 model:\n", model.summary())
    print(
        f"Q3 slope: {
            model.params['pct_change_pc_spend']:.4g}; " f"p={
            model.pvalues['pct_change_pc_spend']:.4g}; R-squared={
                model.rsquared:.4f}")
    OUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(data["pct_change_pc_spend"], data["unemp_change_pp"], alpha=.8)
    for _, row in data.loc[data["pct_change_pc_spend"].abs().nlargest(
            5).index].iterrows():
        ax.annotate(
            row["state_code"],
            (row["pct_change_pc_spend"],
             row["unemp_change_pp"]))
    ax.axhline(0, color="gray", linewidth=.8)
    ax.axvline(0, color="gray", linewidth=.8)
    ax.set(title="Spending Change vs. Unemployment Change, FY2015–FY2023",
           xlabel="Per-capita DoD obligation change (%)",
           ylabel="Unemployment rate change (percentage points)")
    fig.tight_layout()
    fig.savefig(OUT / "q3_change_scatter.png", dpi=180)
    plt.close(fig)
    _plot_model_diagnostics(model, "q3")


def collect_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch all source data and build the three research tables."""
    table_a = load_data.build_table_a()
    table_b = load_data.build_table_b()
    table_c = load_data.build_table_c()
    return table_a, table_b, table_c


def table_missingness(frame: pd.DataFrame) -> pd.DataFrame:
    """Return per-column null counts and percentages."""
    return pd.DataFrame({
        "missing_rows": frame.isna().sum(),
        "missing_pct": (frame.isna().mean() * 100).round(2),
    })


def quantitative_summary(
        frame: pd.DataFrame,
        columns: list[str]) -> pd.DataFrame:
    """Return seven-number summaries, including count for transparency."""
    existing = [column for column in columns if column in frame]
    if not existing:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    return frame[existing].describe().T[SUMMARY_COLUMNS].round(3)


def _save_csvs(tables: tuple[pd.DataFrame, ...]) -> None:
    OUT.mkdir(exist_ok=True)
    for name, frame in zip(("table_a", "table_b", "table_c"), tables):
        frame.to_csv(OUT / f"{name}.csv", index=False)
        table_missingness(frame).to_csv(OUT / f"{name}_missingness.csv")


def make_figures(a: pd.DataFrame, b: pd.DataFrame,
                 c: pd.DataFrame) -> list[tuple[plt.Figure, str, str]]:
    """Build two labeled, captioned visualizations for each joined dataset."""
    figures = []

    top = a.sort_values("amount", ascending=False).copy()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(top["state_code"], top["amount"] / 1e9, color="#245b8f")
    ax.set(
        title="FY2023 DoD Contract Obligations: Top 10 States",
        xlabel="Place-of-performance state",
        ylabel="Obligations ($ billions)")
    ax.tick_params(axis="x", rotation=45)
    figures.append(
        (fig,
         "Figure 1. Ten states with the largest FY2023 DoD obligations.",
         "Each bar is a USAspending total, ranked from highest to lowest. "
         "The plot shows how obligations are concentrated by state."))

    sectors = [c for c in a.columns if c.isdigit() and len(c) == 2]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if sectors:
        amounts = a.set_index("state_code")[sectors]
        leading = amounts.sum().nlargest(5).index.tolist()
        amounts["Other sectors"] = amounts.drop(columns=leading).sum(axis=1)
        amounts = amounts[leading + ["Other sectors"]]
        shares = amounts.div(
            amounts.sum(
                axis=1).replace(
                0,
                pd.NA),
            axis=0) * 100
        shares.plot(kind="bar", stacked=True, ax=ax, colormap="tab20")
        ax.legend(
            title="NAICS sector",
            bbox_to_anchor=(.5, -.25),
            loc="upper center",
            ncol=3,
            fontsize=8)
    ax.set(
        title="NAICS Sector Mix Within the Top 10 States",
        xlabel="Place-of-performance state",
        ylabel="Share of state NAICS obligations (%)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(rect=(0, .16, 1, 1))
    figures.append(
        (fig,
         "Figure 2. NAICS sector composition of FY2023 obligations by state.",
         "Bars normalize each state's NAICS obligations to 100 percent "
         "and stack by the first two NAICS digits. The mix reveals whether "
         "state totals come from similar sectors."))

    fig, ax = plt.subplots(figsize=(7, 5))
    points = ax.scatter(
        b["median_household_income"] / 1000,
        b["dod_per_capita"],
        c=b["bachelors_or_higher_pct"],
        cmap="viridis",
        alpha=.8)
    fig.colorbar(
        points,
        ax=ax,
        label="Adults with bachelor's degree or higher (%)")
    ax.set(
        title="Household Income and FY2023 DoD Spending per Person",
        xlabel="Median household income ($ thousands)",
        ylabel="DoD obligations per capita ($)")
    figures.append(
        (fig,
         "Figure 3. State income compared with DoD obligations per resident.",
         "Each point is a state; color encodes bachelor's degree attainment. "
         "This joined-data scatter plot "
         "explores economic measures and educational attainment."))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(
        b["bachelors_or_higher_pct"],
        b["dod_per_capita"],
        color="#9b4f96",
        alpha=.8)
    ax.set(title="Education and FY2023 DoD Spending per Person",
           xlabel="Adults with bachelor's degree or higher (%)",
           ylabel="DoD obligations per capita ($)")
    figures.append(
        (fig,
         "Figure 4. Degree attainment vs DoD obligations per resident.",
         "Each point is one state in the joined data. The plot shows how "
         "the education control "
         "varies with spending before the planned multiple regression."))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(
        c["pct_change_pc_spend"],
        c["unemp_change_pp"],
        color="#d07a29",
        alpha=.8)
    ax.axhline(0, color="gray", linewidth=.8)
    ax.axvline(0, color="gray", linewidth=.8)
    ax.set(
        title="Change in Spending per Capita and Unemployment, FY2015–FY2023",
        xlabel="Change in DoD obligations per capita (%)",
        ylabel="Change in unemployment rate (percentage points)")
    figures.append(
        (fig,
         "Figure 5. Changes in per-capita DoD obligations and unemployment.",
         "Each point is a state. Zero lines separate increases and decreases; "
         "the scatter reveals direction, spread, and influential states."))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(c["unemp_change_pp"], bins=10, color="#548f72", edgecolor="white")
    ax.set(title="Distribution of State Unemployment Changes, 2015–2023",
           xlabel="Unemployment rate change (percentage points)",
           ylabel="Number of states")
    figures.append(
        (fig,
         "Figure 6. Distribution of state unemployment changes, 2015–2023.",
         "Annual-average LAUS rates are differenced as 2023 minus 2015. "
         "The histogram shows the spread of the outcome across states."))
    return figures


def _summary_text(frame: pd.DataFrame, fields: list[str]) -> str:
    summary = quantitative_summary(frame, fields)
    if summary.empty:
        return "No requested quantitative fields are available."
    lines = []
    for variable, values in summary.iterrows():
        lines.append(
            f"{variable}: n={values['count']:.0f}, mean={values['mean']:.2f}, "
            f"SD={values['std']:.2f}, min={values['min']:.2f}, "
            f"Q1={values['25%']:.2f}")
        lines.append(
            f"  median={values['50%']:.2f}, Q3={values['75%']:.2f}, "
            f"max={values['max']:.2f}")
    return "\n".join(lines)


def write_report(tables: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
                 figures: list[tuple[plt.Figure, str, str]],
                 github_url: str = "") -> None:
    """Write tables and figures to an 11-point, numbered-page PDF."""
    a, b, c = tables
    OUT.mkdir(exist_ok=True)
    pdf_path = Path("eda.pdf")
    with PdfPages(pdf_path) as pdf:
        title_body = [
            "Avi Agola",
            "",
            "Summary of Research Questions",
            "(1) Which states and NAICS sectors received the most FY2023",
            "DoD contract obligations? (2) How does state income relate",
            "to per-capita spending, controlling for education? Does it",
            "persist without VA and MD? DC is outside the 50-state sample.",
            "(3) How are per-capita obligation changes related to",
            "unemployment",
            "changes between FY2015 and FY2023?",
            "",
            "Motivation",
            "This project examines defense contracting's geographic",
            "distribution and state outcomes tied to contract dollars.",
            "Median household income reduces sensitivity to a few high",
            "earners. These associations do not establish causation.",
            "",
            "Dataset and Method",
            "Table A joins FY2023 state totals to NAICS sectors for the top",
            "ten states. Table B joins FY2023 obligations with ACS income,",
            "population, and degree attainment. Table C joins FY2015/2023",
            "obligations and population with BLS LAUS unemployment rates.",
            "Postal state codes map to FIPS. Spending is nominal.",
            "Rows represent states: A has ten, B and C have 50. Columns",
            "contain identifiers, totals, sector amounts, ACS data, and",
            "derived per-capita values and changes."]
        if github_url:
            title_body.insert(1, "GitHub repository: " + github_url)
        pages = [
            ("Data behind Defense Spending — EDA", "\n".join(title_body)),
            ("EDA Results: Table A", "\n".join([
                f"Size: {len(a)} rows × {len(a.columns)} columns.",
                "Each row is a top-ten state. Sector columns aggregate",
                "six-digit NAICS codes into two-digit sectors.",
                "",
                "Top-state amount summary (dollars):",
                _summary_text(a, ["amount"]),
                "",
                "Missingness by column:",
                table_missingness(a).to_string(),
                "",
                "NAICS shares use each state's sector spending as",
                "the denominator. Figures 1–2 show totals and sector mix."]),),
            ("EDA Results: Table B", "\n".join([
                f"Size: {len(b)} rows × {len(b.columns)} columns.",
                "Each row is a state. Variables include DoD obligations,",
                "median household income, population, degree attainment, and",
                "obligations per capita.",
                "",
                "Variable summaries:",
                _summary_text(b, ["amount", "median_household_income",
                                  "population", "bachelors_or_higher_pct",
                                  "dod_per_capita"]),
                "",
                "Missingness by column:",
                table_missingness(b).to_string(),
                "",
                "Income measures household resources. Population is the",
                "per-capita denominator; degree attainment is a model",
                "control. Figures 3–4 show the joined measures."]),),
            ("EDA Results: Table C", "\n".join([
                f"Size: {len(c)} rows × {len(c.columns)} columns.",
                "Each row is a state. Variables include spend and population",
                "at both endpoints, unemployment rates, and derived changes.",
                "",
                "Variable summaries:",
                _summary_text(c, ["dod_pc_2015", "dod_pc_2023",
                                  "pct_change_pc_spend",
                                  "unemployment_rate_2015",
                                  "unemployment_rate_2023",
                                  "unemp_change_pp"]),
                "",
                "Missingness by column:",
                table_missingness(c).to_string(),
                "",
                "The analysis relates per-capita obligation percent changes",
                "to unemployment point changes. Percent changes may",
                "be unstable with a small FY2015 denominator. Figures 5–6",
                "show changes and unemployment outcomes."]),),
            ("Challenge Goals, Work Plan, and Trust", "\n".join([
                "Challenge goals",
                "Three state-level joins address the multiple-dataset",
                "goal. For validity, test a zero-slope null and inspect",
                "linearity, residual spread, influential points, and residual",
                "normality before relying on OLS p-values. DC is outside the",
                "50 states and is excluded from the analysis.",
                "",
                "Work plan evaluation",
                "The proposal estimates hours but has no actual time log.",
                "Update this section with time spent and remaining effort.",
                "Remaining work includes reviewing definitions and outliers,",
                "interpreting diagnostics, and finalizing citations and the",
                "public repository link.",
                "",
                "Testing and collaboration",
                "The pipeline exports data tables and missingness counts.",
                "Assert unique state keys, coverage, and expected row counts,",
                "and nonnegative population. Record collaborators",
                "and resources consulted; they cannot be inferred from",
                "the files currently available."]),),
        ]
        for page_number, (title, body) in enumerate(pages, start=1):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(.09, .94, title, fontsize=16, weight="bold", va="top")
            fig.text(.09, .89, body, fontsize=11,
                     va="top", linespacing=1.35, wrap=True)
            fig.text(.5, .035, str(page_number), ha="center", fontsize=9)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
        for pair_start in range(0, len(figures), 2):
            fig = plt.figure(figsize=(8.27, 11.69))
            pair = figures[pair_start:pair_start + 2]
            for offset, (chart, caption, explanation) in enumerate(pair):
                chart.set_size_inches(7.0, 3.5)
                chart.tight_layout()
                chart.canvas.draw()
                image = chart.canvas.buffer_rgba()
                chart_top = .91 - offset * .43
                ax = fig.add_axes([.08, chart_top - .30, .84, .30])
                ax.imshow(image, aspect="auto")
                ax.axis("off")
                caption_y = chart_top - .30
                fig.text(.09, caption_y, caption, fontsize=11,
                         weight="bold", va="top", wrap=True)
                fig.text(.09, caption_y - .045, explanation, fontsize=11,
                         va="top", wrap=True, linespacing=1.2)
                plt.close(chart)
            page_number = len(pages) + pair_start // 2 + 1
            fig.text(.5, .035, str(page_number), ha="center", fontsize=9)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Wrote {pdf_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--github",
        default="",
        help="Optional public GitHub URL to print in the report")
    args = parser.parse_args()
    tables = collect_tables()
    _save_csvs(tables)
    table_a, table_b, table_c = tables
    sector_columns = [column for column in table_a
                      if str(column).isdigit() and len(str(column)) == 2]
    describe_table(table_a,
                   "Table A: state spending and NAICS sectors",
                   ["state_code", "amount"] + sector_columns)
    describe_table(table_b,
                   "Table B: spending and ACS measures",
                   ["state_code",
                    "amount",
                    "median_household_income",
                    "population",
                    "bachelors_or_higher_pct",
                    "dod_per_capita"])
    describe_table(table_c,
                   "Table C: spending, population, and LAUS",
                   ["state_code",
                    "dod_pc_2015",
                    "dod_pc_2023",
                    "pct_change_pc_spend",
                    "unemployment_rate_2015",
                    "unemployment_rate_2023",
                    "unemp_change_pp"])
    share = top5_share(table_a)
    print(f"Top-five share of national FY2023 obligations: {share:.2%}")
    plot_q1(table_a)
    check_q2_assumptions(table_b)
    check_q3_assumptions(table_c)
    figures = make_figures(*tables)
    write_report(tables, figures, args.github)
    for name, frame in zip(("A", "B", "C"), tables):
        print(
            f"Table {name}: {
                frame.shape[0]} rows x {
                frame.shape[1]} columns")
        print(table_missingness(frame).to_string())


if __name__ == "__main__":
    main()
