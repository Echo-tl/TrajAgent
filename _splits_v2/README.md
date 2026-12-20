# Frozen dataset split manifests

Copy the JSON files in this directory into <data-root>/dataset/input_format/_splits_v2/ (or <input_format>/_splits_v2/). The manifests contain indices or IDs and file digests. Dataset files must be deployed separately. Use the versions matching the SHA256 values in skills/traj-modeling/specs/training_budgets.json. Run python -m harness.splits --data-root <data-root> before training to verify the deployment.

Each manifest is copied byte-for-byte from the prepared data directory. Do not reformat it, because the runtime validates the manifest SHA256. The three GETNext/TrajCL manifests are included for their corresponding upcoming route configurations.
