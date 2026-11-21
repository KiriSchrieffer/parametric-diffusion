# PhD application text

## CV

- Implemented and audited residual-based fallback for POD–Galerkin diffusion, finding that 12 of 20 out-of-range fallbacks were unnecessary.

## Statement of purpose

I used a residual upper bound to decide when to accept a POD–Galerkin solution for parametric diffusion at a prescribed error tolerance and when to fall back to a full-order solve. Across 40 held-out parameters, every returned solution met the same-grid tolerance, and the reduced model already met it in 12 of the 20 out-of-range fallbacks. This led me to ask whether a sharper lower bound on the diffusion operator’s smallest eigenvalue could reduce unnecessary fallbacks while preserving the error guarantee.

## Evidence

The run used the frozen evaluation configuration. The pointwise audit reports the pre-fallback ROM error, the error of the returned solution, and the tolerance for every case. The out-of-range row of the count table supplies the 12 conservative fallbacks out of 20, and the total row supplies the 40 held-out parameters. [Frozen configuration](../experiments/pod_evaluation.json) · [Pointwise decision audit](../results/pod/fallback/decision_audit.csv) · [Decision counts](../results/pod/fallback/decision_counts.csv)
