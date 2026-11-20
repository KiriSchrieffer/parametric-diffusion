"""Execute the frozen online policy, then audit its decisions against the FOM."""

import csv
from math import isclose, sqrt

import matplotlib as mpl
import numpy as np

from experiments.check_pod_bound import (
    OUTPUT as D6_OUTPUT,
    POD_RESULTS,
    ROOT,
    TEST_SPLITS,
    load_config,
    load_modes,
)
from experiments.evaluate_pod import PLOT_STYLE, make_error_axes, plot_bound_and_tolerance
from experiments.fallback_brief import compile_brief, render_brief
from experiments.output import write_csv
from parametric_diffusion.fallback import solve_with_fallback
from parametric_diffusion.fom import solve_fom


OUTPUT = POD_RESULTS / "fallback"


def make_decisions(config, basis):
    return [
        (split, mu, solve_with_fallback(mu, basis, config["tau"]))
        for split in TEST_SPLITS
        for mu in config["parameters"][split]
    ]


def audit_decisions(config, decisions):
    tau = config["tau"]
    scale = sqrt(config["h"])
    rows = []
    for split, mu, result in decisions:
        if result.decision == "fallback":
            u_fom = result.u_returned
            audit_fom_calls = 0
        else:
            _, u_fom = solve_fom(mu, config["N"])
            audit_fom_calls = 1

        e_rom = scale * float(np.linalg.norm(u_fom - result.u_rom))
        e_final = scale * float(np.linalg.norm(u_fom - result.u_returned))
        if result.decision == "accept":
            audit_class = "correct_accept" if e_rom <= tau else "false_accept"
        else:
            audit_class = "unnecessary_fallback" if e_rom <= tau else "necessary_fallback"

        rows.append({
            "split": split,
            "mu": mu,
            "Delta": result.delta,
            "tau": tau,
            "decision": result.decision,
            "e_ROM": e_rom,
            "e_final": e_final,
            "audit_class": audit_class,
            "online_fom_calls": result.online_fom_calls,
            "audit_fom_calls": audit_fom_calls,
            "final_within_tolerance": e_final <= tau,
            "rho_h": result.rho_h,
            "alpha_h": result.alpha_h,
        })
    return rows


def count_decisions(rows):
    totals = []
    for split in (*TEST_SPLITS, "total"):
        cases = rows if split == "total" else [row for row in rows if row["split"] == split]
        totals.append({
            "split": split,
            "tests": len(cases),
            "accepted": sum(row["decision"] == "accept" for row in cases),
            "fallbacks": sum(row["decision"] == "fallback" for row in cases),
            "false_accepts": sum(row["audit_class"] == "false_accept" for row in cases),
            "necessary_fallbacks": sum(row["audit_class"] == "necessary_fallback" for row in cases),
            "unnecessary_fallbacks": sum(row["audit_class"] == "unnecessary_fallback" for row in cases),
            "online_fom_calls": sum(row["online_fom_calls"] for row in cases),
            "audit_fom_calls": sum(row["audit_fom_calls"] for row in cases),
        })
    return totals


def check_audit(rows, totals):
    for group in totals:
        split = group["split"]
        if group["accepted"] + group["fallbacks"] != group["tests"]:
            raise RuntimeError(f"Decision count mismatch in {split}")
        if group["necessary_fallbacks"] + group["unnecessary_fallbacks"] != group["fallbacks"]:
            raise RuntimeError(f"Fallback classification count mismatch in {split}")
        if group["online_fom_calls"] != group["fallbacks"] or group["audit_fom_calls"] != group["accepted"]:
            raise RuntimeError(f"FOM call count mismatch in {split}")

    problems = []
    for row in rows:
        mu = row["mu"]
        fallback = row["Delta"] > row["tau"]
        if (row["decision"] == "fallback") != fallback or row["online_fom_calls"] != int(fallback):
            problems.append(f"mu={mu:g}: decision or online call count disagrees with Delta > tau")
        if row["audit_fom_calls"] != int(not fallback):
            problems.append(f"mu={mu:g}: audit call count disagrees with reuse of the online FOM")
        if not row["final_within_tolerance"]:
            problems.append(
                f"mu={mu:g}: {row['decision']} returned e_final={row['e_final']:.9e} "
                f"above tau={row['tau']:.9e} ({row['audit_class']})"
            )
    if problems:
        raise RuntimeError("\n".join(problems))


def check_against_d6(rows, k):
    with (D6_OUTPUT / "test_errors.csv").open(encoding="utf-8", newline="") as handle:
        archive = list(csv.DictReader(handle))
    prior = {(row["split"], float(row["mu"]), int(row["k"])): row for row in archive}
    if len(prior) != len(archive):
        raise RuntimeError("D6 archive contains duplicate test cases")

    gaps = {"e_ROM": 0.0, "Delta": 0.0}
    problems = []
    for row in rows:
        key = row["split"], row["mu"], k
        reference = prior.pop(key, None)
        if reference is None:
            problems.append(f"mu={row['mu']:g} ({row['split']}): missing frozen case in D6")
            continue
        for field, archived_field, atol in (("e_ROM", "e_h", 5e-14), ("Delta", "Delta", 5e-12)):
            value = row[field]
            expected = float(reference[archived_field])
            gaps[field] = max(gaps[field], abs(value - expected))
            if not isclose(value, expected, rel_tol=1e-7, abs_tol=atol):
                problems.append(
                    f"mu={row['mu']:g} ({row['split']}): {field}={value:.9e}, "
                    f"D6 {archived_field}={expected:.9e}"
                )
    for split, mu, dimension in sorted(prior):
        problems.append(f"mu={mu:g} ({split}, k={dimension}): D6 case absent from the current audit")
    if problems:
        raise RuntimeError("\n".join(problems))
    return gaps


def make_fallback_figure(config, rows):
    figure, ax = make_error_axes(config, figsize=(7.2, 3.8))
    for decision, label, color, marker in (
        ("accept", r"ROM accepted ($e_\mathrm{ROM}$)", "#176391", "o"),
        ("fallback", r"FOM fallback ($e_\mathrm{ROM}$)", "#b94720", "s"),
    ):
        cases = [row for row in rows if row["decision"] == decision]
        ax.scatter(
            [row["mu"] for row in cases], [row["e_ROM"] for row in cases],
            s=24, color=color, marker=marker, linewidths=0, label=label, zorder=3,
        )
    plot_bound_and_tolerance(ax, config, rows)
    ax.set_ylabel("Discrete error or bound")
    ax.set_title(
        f"Residual-bound fallback ($N={config['N']}$, $k={config['k']}$)",
        loc="left", fontweight="semibold",
    )
    ax.legend(loc="upper left", frameon=False, fontsize=9, markerscale=1.15)
    return figure


def main():
    config = load_config()
    basis = load_modes(config)[:, :config["k"]]
    decisions = make_decisions(config, basis)
    rows = audit_decisions(config, decisions)
    totals = count_decisions(rows)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "decision_audit.csv", rows)
    write_csv(OUTPUT / "decision_counts.csv", totals)
    np.savez_compressed(
        OUTPUT / "solutions.npz",
        split=[row["split"] for row in rows],
        mu=[row["mu"] for row in rows],
        x=decisions[0][2].x,
        u_rom=np.stack([result.u_rom for _, _, result in decisions]),
        u_returned=np.stack([result.u_returned for _, _, result in decisions]),
    )
    check_audit(rows, totals)
    gaps = check_against_d6(rows, config["k"])

    with mpl.rc_context(PLOT_STYLE):
        figure = make_fallback_figure(config, rows)
        figure.savefig(
            OUTPUT / "fallback_decisions.pdf",
            metadata={"CreationDate": None, "ModDate": None},
        )
    source = ROOT / "docs" / "POD_Fallback_Brief.html"
    source.write_text(render_brief(config, rows, totals), encoding="utf-8", newline="\n")
    compile_brief(source)

    total = totals[-1]
    print(
        f"Audited {total['tests']} returned solutions with {total['online_fom_calls']} online "
        f"FOM calls and {total['audit_fom_calls']} audit-only calls."
    )
    print(f"Maximum absolute differences from D6: e_ROM={gaps['e_ROM']:.3e}, Delta={gaps['Delta']:.3e}.")


if __name__ == "__main__":
    main()
