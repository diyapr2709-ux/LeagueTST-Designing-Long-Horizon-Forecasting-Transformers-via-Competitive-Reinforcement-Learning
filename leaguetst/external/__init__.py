"""PatchTST lookup tables on external public datasets, with ETTh1 and ILI held out.

guard: the deny list and the manifest checks. fingerprint: the content check against ETTh1 and ILI.
readers: one reader per file format. tasks: task folders (train and validation rows only) and their
loaders. split: the seeded training and held-out split. table: one table entry with the audited recipe.
jobs: config subsets, Slurm job specs and the pilot check.
"""
