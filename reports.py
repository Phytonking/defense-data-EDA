"""
Module 2: Report summaries, plots, and assumption checks.
Run with: python reports.py
"""
from __future__ import annotations
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
import data as load_data
import os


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
    """Return top-five states' share of 50-state FY2023 DoD obligations."""
    if "amount" not in table_a.columns:
        raise ValueError("table_a must include an amount column")
    national_total = table_a["amount"].sum()
    if national_total == 0:
        return float("nan")
    return float(
        table_a.nlargest(
            5,
            "amount")["amount"].sum() / national_total)


def plot_q1(table_a: pd.DataFrame) -> None:
    """Save top-ten obligations and stacked sector-share charts as PNGs."""
    ranked = table_a.sort_values("amount", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(ranked["state_code"], ranked["amount"] / 1e9, color="#245b8f")
    ax.set(title="FY2023 DoD Contract Obligations: Top 10 States",
           xlabel="State", ylabel="Obligations ($ billions)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig("figures/q1_top10_states.png", dpi=180)
    plt.close(fig)
    sectors = [column for column in table_a.columns
               if column in load_data.sector_codes.values()
               or column == "Other"]
    fig, ax = plt.subplots(figsize=(11, 6))
    if sectors:
        amounts = ranked.set_index("state_code")[sectors]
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
    fig.savefig("figures/q1_sector_shares.png", dpi=180)
    plt.close(fig)


def analyze_q2(table_b: pd.DataFrame):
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
        data=data).fit(cov_type="HC3")
    print("Q2 model:\n", model.summary())
    print(f"Q2 DoD spending coefficient ({spend}): {model.params[spend]:.4g}; "
          f"p={model.pvalues[spend]:.4g}; R-squared={model.rsquared:.4f}")
    cooks = model.get_influence().cooks_distance[0]
    is_influential = cooks > 4 / len(data)
    print("Q2 influential states (Cook's D > 4/n):",
          data.loc[is_influential, "state_code"].tolist())
    without_outliers = data[~is_influential]
    reduced = smf.ols(
        f"median_household_income ~ {spend} + bachelors_or_higher_pct",
        data=without_outliers).fit(cov_type="HC3")
    print(
        "Q2 excluding influential states: "
        f"coefficient={reduced.params[spend]:.4g}, "
        f"p={reduced.pvalues[spend]:.4g}, "
        f"R-squared={reduced.rsquared:.4f}")
    fig, ax = plt.subplots(figsize=(8, 6))
    for state, group in data.groupby(
            is_influential):
        ax.scatter(group["dod_per_capita"], group["median_household_income"],
                   label="Influential states" if state else "Other states")
    for _, row in data[is_influential].iterrows():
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
    fig.savefig("figures/q2_income_spending_scatter.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(
        data["bachelors_or_higher_pct"],
        data["dod_per_capita"],
        color="#9b4f96",
        alpha=.8)
    ax.set(title="Education and FY2023 DoD Spending per Person",
           xlabel="Adults with bachelor's degree or higher (%)",
           ylabel="DoD obligations per capita ($)")
    fig.tight_layout()
    fig.savefig("figures/q2_education_spending_scatter.png", dpi=180)

    fig, ax = plt.subplots(figsize=(8, 6))
    sm.graphics.plot_partregress(
        endog="median_household_income",
        exog_i=spend,
        exog_others=["bachelors_or_higher_pct"],
        data=data,
        obs_labels=data["state_code"].where(is_influential, ""),
        ax=ax
    )
    ax.set(title="Income vs. defense spending (FY2023)",                 
           xlabel="log DoD $ per resident, adjusted for education",            
           ylabel="Median household income, adjusted for education ($)")       
    fig.tight_layout()                                              # new
    fig.savefig("figures/q2_partial_regression.png", dpi=180)  
    _plot_model_diagnostics(model, "q2")
    return model, reduced


def _plot_model_diagnostics(model, prefix: str) -> None:
    """Save residual-versus-fitted and normal Q-Q diagnostics."""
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
    fig.savefig(f"figures/{prefix}_diagnostics.png", dpi=180)
    plt.close(fig)


def analyze_q3(table_c: pd.DataFrame):
    """Fit Q3 OLS and plot change relationship and residual normality."""
    required = ["pct_change_pc_spend", "unemp_change_pp", "state_code"]
    data = table_c.dropna(subset=required).copy()
    # Extreme percentage changes can result from a small FY2015 base;
    # label the five largest absolute changes for inspection, not automatic
    # removal.
    model = smf.ols(
        "unemp_change_pp ~ pct_change_pc_spend"
        " + unemployment_rate_2015",
        data=data).fit(cov_type="HC3")
    print("Q3 model:\n", model.summary())
    print(
        f"Q3 slope: {
            model.params['pct_change_pc_spend']:.4g}; " f"p={
            model.pvalues['pct_change_pc_spend']:.4g}; R-squared={
                model.rsquared:.4f}")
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
    fig.savefig("figures/q3_change_scatter.png", dpi=180)
    plt.close(fig)
    _plot_model_diagnostics(model, "q3")
    return model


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


def _save_csvs(tables: tuple[pd.DataFrame, ...]) -> None:
    for name, frame in zip(("table_a", "table_b", "table_c"), tables):
        frame.to_csv(f"data/{name}.csv", index=False)
        table_missingness(frame).to_csv(f"data/{name}_missingness.csv")


def plot_spending_effects(q2_model, q2_reduced, q3_model) -> None:
    """
    function to plot all spending effects
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 3))
    #q2
    est = q2_model.params["log_spend_pc"]
    low, high = q2_model.conf_int().loc["log_spend_pc"]
    axes[0].errorbar(est, 1, xerr=[[est - low], [high - est]],
                     fmt="o", capsize=4, color="black")
    #q2_reduced
    est = q2_reduced.params["log_spend_pc"]
    low, high = q2_reduced.conf_int().loc["log_spend_pc"]
    axes[0].errorbar(est, 0, xerr=[[est - low], [high - est]],
                     fmt="o", capsize=4, color="black")
    #q2_plots
    axes[0].set_ylim(-0.5, 1.5)
    axes[0].axvline(0, color="gray", linestyle="--")   # dashed line at zero
    axes[0].set_yticks([0, 1])                         # which y spots get names
    axes[0].set_yticklabels(["Without AK, HI, VT", "All 50 states"])
    axes[0].set_xlabel("Income change per 1-unit increase in log DoD $/resident")
    axes[0].set_title("Q2: Income")
    #q3
    est = q3_model.params["pct_change_pc_spend"]
    low, high = q3_model.conf_int().loc["pct_change_pc_spend"]
    axes[1].errorbar(est, 0, xerr=[[est - low], [high - est]],
                     fmt="o", capsize=4,color="black")
    axes[1].set_ylim(-0.5, 0.5)
    axes[1].axvline(0, color="gray", linestyle="--")   # dashed line at zero
    axes[1].set_yticks([])                         # which y spots get names
    axes[1].set_yticklabels([])  # the names, same order
    axes[1].set_xlabel("pp change in unemployment per 1% spending growth")
    axes[1].set_title("Q3: Unemployment (Controlling for 2015 unemployment)")

    
    fig.suptitle("Effect of defense spending, with 95% confidence intervals")
    fig.tight_layout()
    fig.savefig("figures/spending_effects.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    tables = collect_tables()
    _save_csvs(tables)
    table_a, table_b, table_c = tables
    sector_columns = [column for column in table_a.columns
                      if column in load_data.sector_codes.values()
                      or column == "Other"]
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
    share = top5_share(table_b)
    print(f"Top-five share of 50-state FY2023 obligations: {share:.2%}")
    plot_q1(table_a)
    q2_model, q2_reduced = analyze_q2(table_b)
    q3_model = analyze_q3(table_c)
    plot_spending_effects(q2_model, q2_reduced, q3_model)
    for name, frame in zip(("A", "B", "C"), tables):
        print(
            f"Table {name}: {
                frame.shape[0]} rows x {
                frame.shape[1]} columns")
        print(table_missingness(frame).to_string())


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    main()
