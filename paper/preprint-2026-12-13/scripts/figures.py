"""Figures and their data for the preprint.  Reads raw episodes only; writes figures/*.pdf, *.png and data.json.
Run directories that live on unmerged branches come from LIST_ORDER_REPO and CONFIRM_V2_REPO (default: this repository)."""
import collections, csv, json, os, random, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
HERE = Path(__file__).resolve().parent; OUT = HERE.parent / "figures"; ROOT = HERE.parents[2]
LO, V2 = Path(os.environ.get("LIST_ORDER_REPO", ROOT)), Path(os.environ.get("CONFIRM_V2_REPO", ROOT))
N, G, O, U, P, S = "none", "generic_check", "generic_check_own_note", "probe_first_cue", "probe_first_gate", "probe_first_symmetric"
LABEL = {N: "No help", G: "Generic check", O: "Note + generic check", U: "Targeted check", P: "Targeted check + note", S: "Symmetric check"}
COLOR = {N: "#7a7a7a", G: "#4a3aa7", O: "#f2a600", U: "#1baf7a", P: "#eb6834", S: "#2a78d6"}
MARK = {N: "o", G: "s", O: "X", U: "^", P: "D", S: "P"}
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.bbox": "tight"})
DATA = {}

def load(repo, run):
    with open(repo / "results/raw" / run / "main.jsonl", encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if r.get("unit_set") != "stability"]   # an infrastructure error has solved = False and counts as not completed

def rate(rows, key=lambda r: bool(r["solved"]), draws=4000):
    """Share in per cent with a family bootstrap interval."""
    fam = collections.defaultdict(list)
    for r in rows: fam[r["family_id"]].append(key(r))
    f = [(sum(v), len(v)) for v in fam.values()]; k, n = sum(a for a, _ in f), sum(b for _, b in f)
    if not n: return None
    rng = random.Random(0); b = []
    for _ in range(draws):
        s = rng.choices(f, k=len(f)); b.append(100 * sum(a for a, _ in s) / sum(c for _, c in s))
    b.sort(); return {"k": k, "n": n, "pct": 100 * k / n, "lo": b[int(.025 * draws)], "hi": b[int(.975 * draws)]}

def pick(rows, arm, state, level="gen"):
    return [r for r in rows if r["arm"] == arm and (r["state"] == "feasible") == (state == "valid") and r.get("level", "gen") == level]

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=170); plt.close(fig)

def err(ax, x, d, c, **k): ax.errorbar(x, d["pct"], yerr=[[d["pct"] - d["lo"]], [d["hi"] - d["pct"]]], color=c, lw=1.1, capsize=0, zorder=2, **k)

def budget():
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.9), sharey=True); DATA["budget"] = {}
    for ax, (m, t) in zip(axs, (("gemma4", "Gemma 4 12B"), ("qwen35", "Qwen3.5 9B"))):
        R = load(ROOT, f"scomp-newstruct-budget-{m}-20261209-v1"); ends = []
        for i, a in enumerate((N, G, U, P, S, O)):
            d = {l: rate(pick(R, a, "stale", l)) for l in ("cal", "gen")}; DATA["budget"][f"{m}|{a}"] = d
            pts = [(x + (i - 2.5) * .025, d[l]) for x, l in enumerate(("cal", "gen")) if d[l]]
            for x, v in pts: err(ax, x, v, COLOR[a])
            ax.plot([x for x, _ in pts], [v["pct"] for _, v in pts], color=COLOR[a], lw=2, marker=MARK[a], ms=6.5, mec="white", mew=.9, zorder=3)
            ends.append([d["gen"]["pct"], a])
        ends.sort()
        for j in range(1, len(ends)): ends[j].append(None)
        y = [e[0] for e in ends]
        for _ in range(60):
            for j in range(len(y) - 1):
                g = 4.6 - (y[j + 1] - y[j])
                if g > 0: y[j] -= g / 2; y[j + 1] += g / 2
        for yy, e in zip(y, ends): ax.text(1.12, yy, LABEL[e[1]], va="center", fontsize=7.4)
        ax.set_xlim(-.2, 1.75); ax.set_xticks([0, 1], ["Tight\nstep limit", "Generous\nstep limit"]); ax.set_title(t, loc="left", fontsize=9); ax.grid(axis="x", visible=False); ax.set_ylim(40, 103)
    axs[0].set_ylabel("Tasks completed, stale note (%)"); fig.tight_layout(w_pad=1.5); save(fig, "budget")

def tradeoff():
    runs = [("Gemma 4 12B", ROOT, "scomp-newstruct-confirm-local-gemma4-20261210-v1"), ("Qwen3.5 9B", ROOT, "scomp-newstruct-confirm-local-qwen35-20261210-v1")]
    if (V2 / "results/raw/scomp-newstruct-confirm-v2-haiku-20261212-v1/result.json").exists():
        runs.append(("Claude Haiku (harder tasks)", V2, "scomp-newstruct-confirm-v2-haiku-20261212-v1"))
    fig, axs = plt.subplots(1, len(runs), figsize=(2.35 * len(runs) + .4, 2.9), sharey=True, sharex=True); DATA["tradeoff"] = {}
    for ax, (t, repo, run) in zip(axs, runs):
        R = load(repo, run)
        for a in (N, G, O, P, S):
            v, s = rate(pick(R, a, "valid")), rate(pick(R, a, "stale")); DATA["tradeoff"][f"{t}|{a}"] = {"valid": v, "stale": s}
            err(ax, v["pct"], s, COLOR[a]); ax.errorbar(v["pct"], s["pct"], xerr=[[v["pct"] - v["lo"]], [v["hi"] - v["pct"]]], color=COLOR[a], lw=1.1, zorder=2)
            ax.plot(v["pct"], s["pct"], MARK[a], color=COLOR[a], ms=8, mec="white", mew=1, zorder=3, label=LABEL[a])
        ax.set_title(t, loc="left", fontsize=8.6); ax.set_xlim(52, 103); ax.set_ylim(15, 103); ax.set_xlabel("Completed, note valid (%)")
    axs[0].set_ylabel("Completed, note stale (%)"); h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1); fig.legend(h, l, loc="upper center", bbox_to_anchor=(.5, 0.02), ncol=5, frameon=False, fontsize=7.6, handletextpad=.2, columnspacing=1.2); save(fig, "tradeoff")

def failures():
    R = {(r["model"], r["arm"]): r for r in csv.DictReader(open(ROOT / "docs/audits/why-symmetric-2026-12-13/failures.csv", encoding="utf-8")) if r["experiment"] == "BUDGET"}
    E = "gate_explicit"; arms = (O, E, P, U, N, G, S); lab = {**LABEL, E: "Targeted check + note\n+ routes named"}
    parts = (("Built a route after finding its item empty", ("built_note_route_found_empty", "built_dead_third_found_empty"), "#ec4647"), ("Built a dead route of unknown stock, untested", ("built_note_route_untested", "built_dead_third_untested"), "#7f7f7f"), ("Built a dead route whose stock was listed as 0", ("built_dead_printed_zero",), "#b0b0b0"),
             ("Right route, not finished", ("right_route_but_failed",), "#d6d6d6"), ("No route chosen", ("no_commitment",), "#f0f0f0"))
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.75), sharey=True, sharex=True)
    for ax, (m, t) in zip(axs, (("gemma4", "Gemma 4 12B"), ("qwen35", "Qwen3.5 9B"))):
        for i, a in enumerate(arms):
            r = R[(m, a)]; x = 0
            for _, ks, c in parts:
                w = sum(int(r[k]) for k in ks); ax.barh(i, w, left=x, color=c, height=.66, edgecolor="white", lw=1.2)
                if w > 6: ax.text(x + w / 2, i, w, ha="center", va="center", fontsize=7.2, color=INK)
                x += w
            ax.text(x + 1.5, i, f"{x}", va="center", fontsize=7.6, color=MUTED)
        ax.set_yticks(range(len(arms)), [lab[a] for a in arms]); ax.tick_params(axis="y", length=0, labelcolor=INK); ax.set_xlim(0, 100); ax.grid(axis="y", visible=False); ax.set_title(t, loc="left", fontsize=9); ax.set_xlabel("Failed episodes (of 192 stale tasks)")
    fig.tight_layout(w_pad=1.2); fig.legend([plt.Rectangle((0, 0), 1, 1, fc=c, ec="#b5b5b5", lw=.4) for *_, c in parts], [l for l, *_ in parts], loc="upper center", bbox_to_anchor=(.55, 0.03), ncol=2, frameon=False, fontsize=7.6); save(fig, "failures")

def found():
    R = [r for r in csv.DictReader(open(ROOT / "docs/audits/why-symmetric-2026-12-13/found.csv", encoding="utf-8")) if r["k"] == "all"]
    haiku = "CONFIRM-V2" if any(r["experiment"] == "CONFIRM-V2" for r in R) else "CONFIRM"
    cols = (("Gemma 4 12B", "CONFIRM-LOCAL", "gen", "Gemma 4 12B"), ("Qwen3.5 9B", "CONFIRM-LOCAL", "gen", "Qwen3.5 9B"), ("Mistral Small 3.2", "PROBE", "cal", "Mistral Small"),
            ("Gemma 4 31B", "SCALE", "cal", "Gemma 4 31B"), ("Claude Haiku", haiku, "gen", "Claude Haiku"))
    arms = (O, P, U, N, G, S); fig, axs = plt.subplots(1, 5, figsize=(6.9, 2.3), sharey=True, sharex=True)
    for ax, (m, e, l, t) in zip(axs, cols):
        for i, a in enumerate(arms):
            r = [x for x in R if (x["model"], x["arm"], x["experiment"], x["level"]) == (m, a, e, l)] or [x for x in R if a == U and (x["model"], x["arm"], x["experiment"], x["level"]) == (m, a, "BUDGET", l)]
            if not r: ax.text(4, i, "not run", fontsize=6.4, color=MUTED, va="center"); continue
            v, lo, hi = (float(r[0][c]) for c in ("pct", "lo", "hi"))
            ax.plot([lo, hi], [i, i], color=COLOR[a], lw=1.2); ax.plot(v, i, MARK[a], color=COLOR[a], ms=7, mec="white", mew=.9, zorder=3)
            ax.text(min(v, 94), i + .36, f"{int(100 * int(r[0]['found']) / int(r[0]['n']) + .5)}", fontsize=6.8, ha="center", va="center", color=MUTED)
        ax.set_title(t, loc="left", fontsize=8); ax.set_xlim(0, 104); ax.set_xticks([0, 50, 100]); ax.grid(axis="y", visible=False)
    axs[0].set_yticks(range(6), [LABEL[a] for a in arms]); axs[0].tick_params(axis="y", length=0, labelcolor=INK); axs[0].set_ylim(-.5, 5.75)
    fig.supxlabel("Episodes in which the item of the workable route was collected before any valid craft (%)", fontsize=8); fig.tight_layout(w_pad=.6); save(fig, "found")

def order():
    fig, ax = plt.subplots(figsize=(4.7, 2.35)); DATA["order"] = {}; x = 0; ticks = []
    for m, t, base, l in (("gemma4", "Gemma 4 12B", "gate_explicit", "Products named"), ("qwen35", "Qwen3.5 9B", "gate_explicit", "Products named"), ("qwen35", "Qwen3.5 9B", "symmetric", "Items to check")):
        R = load(LO, f"scomp-list-order-{m}-20261212-v1")
        for j, (pos, c) in enumerate((("vfirst", "#4d4d4d"), ("vsecond", "#a9a9a9"))):
            d = rate([r for r in R if r["arm"] == f"{base}_{pos}"]); DATA["order"][f"{m}|{base}|{pos}"] = d
            ax.bar(x + j * .42, d["pct"], width=.39, color=c, label=("Workable route listed earlier" if j == 0 else "Workable route listed later") if x == 0 else None); err(ax, x + j * .42, d, INK); ax.text(x + j * .42, 4, f"{d['pct']:.0f}", ha="center", color="white", fontsize=8)
        ticks.append((x + .21, f"{t}\n{l}")); x += 1.25
    ax.set_xticks(*zip(*ticks)); ax.tick_params(axis="x", length=0, labelcolor=INK); ax.grid(axis="x", visible=False); ax.set_ylim(0, 104); ax.set_ylabel("Tasks completed (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.2), ncol=2, frameon=False, fontsize=7.6); save(fig, "order")

def task():
    fig, ax = plt.subplots(figsize=(6.9, 2.35)); ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")
    def box(x, y, w, t, fc="#ffffff", ec="#8a8a8a", s=7.6): ax.add_patch(FancyBboxPatch((x, y), w, 6.4, boxstyle="round,pad=0.25,rounding_size=1", fc=fc, ec=ec, lw=1)); ax.text(x + w / 2, y + 3.2, t, ha="center", va="center", fontsize=s)
    def arrow(a, b, c="#8a8a8a"): ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, shrinkA=0, shrinkB=0))
    box(1, 14.8, 17, "One scarce core\n(stock 1)", "#f3f3f3")
    for y, col, name, item, state in ((26, "#eb6834", "Route in the note", "needs item A", "A: hidden, empty"), (14.8, "#2a78d6", "Alternative route", "needs item B", "B: in stock"), (3.6, "#8a8a8a", "Third route", "needs item C", "C: empty")):
        arrow((18.6, 18), (29.6, y + 3.2), col); box(30, y, 19, f"First craft:\n{name.lower()}", ec=col); arrow((49.5, y + 3.2), (54.6, y + 3.2), col); box(55, y, 18, f"Later step\n{item}", ec=col); arrow((73.5, y + 3.2), (78.6, y + 3.2), col)
        box(79, y, 20.5, {"#eb6834": "Dead end", "#2a78d6": "Goal completed", "#8a8a8a": "Dead end"}[col] + f"\n({state})", "#eef4fc" if col == "#2a78d6" else "#fbfbfb", col)
    ax.text(15, 27.5, "irreversible:\nspends the core", ha="center", va="center", fontsize=7, color=MUTED); save(fig, "task")

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (task, budget, failures, found, order, tradeoff): f()
    (HERE.parent / "data.json").write_text(json.dumps(DATA, indent=1), encoding="utf-8", newline="\n")
