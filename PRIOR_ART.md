# Prior-art audit checklist (do this in weeks 1-2, before spending compute)

The source blueprint cites several 2025-2026 papers that I could NOT verify. Treat every citation as unconfirmed until
you have opened the paper. Record what you find here; if the answer to Q1-Q3 is "already done cleanly", re-scope toward
the prediction and composition-method parts (E5, E6).

## Questions the audit must answer
1. Has anyone measured *interactions between trained persona/character traits* (not prompted ones) under matched budgets?
2. Has anyone measured *order effects* of sequential persona/behaviour fine-tuning with a recency/forgetting control?
3. Has anyone *predicted* multi-trait fine-tuning outcomes from single-trait runs, or composed traits via adapter merging with calibration?
4. What do the closest methods (Persona Vectors, steering-vector composition, LoRA merging for style) do on the same outcomes?

## Search plan
* arXiv / ACL Anthology / OpenReview: "persona fine-tuning interaction", "trait interference", "multi-trait LoRA merging personality",
  "sequential fine-tuning order effects behavior", "sycophancy warmth fine-tuning", "emergent misalignment narrow fine-tuning",
  "subliminal learning", "persona vectors", "task arithmetic interference", "PCGrad language model fine-tuning".
* Forward-citations of Persona Vectors, TRAIT, the personality-psychometrics paper, and any warmth-vs-accuracy paper.
* Check supplements for ablations that already contain E2/E3-style experiments.

## Log
| paper | link | verified (y/n) | overlaps with | what it does NOT do | action |
|---|---|---|---|---|---|
