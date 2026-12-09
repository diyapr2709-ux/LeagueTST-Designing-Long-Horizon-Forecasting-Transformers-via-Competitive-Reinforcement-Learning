"""LCBench for RQ2-LCB (A41, docs/PLAN.md; constants in configs/rq2lcb.json).

stream: streaming reader of the two JSON files, test keys dropped at parse time. schema: constants, input digests and
the keys pinned by unique suffix. parse: config objects into per-task records. align: the alignment check before any
value. table: a task's derived arrays as a sampled table (label, eligible ids, seed SD, unit cube, snap). search: RE
and TPE on a sampled table through replay's Oracle. referee: E2's recipe with LCBench features and the baselines.
stats: the task-level Wilcoxon, Hodges-Lehmann, Holm and bootstrap.
"""
