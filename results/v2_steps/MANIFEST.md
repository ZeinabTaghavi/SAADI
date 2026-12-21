# Cache manifest

Large files of the v2 step run stay under /mnt/cache/taghavi/saadi_v2/ (plan, "Environment and storage").
One line each: path, size, checksum (sha256; a directory: sha256 over its sorted per-file sha256 list), and the command that recreates it.

| Path | Size | sha256 | Recreate with |
|---|---|---|---|
| /mnt/cache/taghavi/saadi_v2/S3 | 5.0 MB | 487407a9e780b0370f04549d2919dcce10c27078f1cf9bfaa3ed984b484fa35b | `bash experiments/v2_steps/S3/run_mine.sh && bash experiments/v2_steps/S3/run_mine.sh --pass2` |
| /mnt/cache/taghavi/saadi_v2/runs/S0 | 61.3 MB | 308cb89f35fbbfbdd78a1fe397f9a464eaae47921e9907686731d440249f9564 | `bash experiments/v2_steps/S0/run_all.sh (v1, engine)` |
| /mnt/cache/taghavi/saadi_v2/runs/S1 | 22.5 MB | 42bdc0f7173e1d86fbb9b1ff766b1c15efb49d4bac3a390bf96b0405cb71a3f8 | `bash experiments/v2_steps/S1/run_all.sh` |
| /mnt/cache/taghavi/saadi_v2/runs/S1b | 38.4 MB | 6c0fcadc86a7001a969e50fba8b97ae55474b4b69c3df55238f7b27a63e5c47a | `bash experiments/v2_steps/S1b/run_all.sh` |
| /mnt/cache/taghavi/saadi_v2/runs/S2 | 10.6 MB | 97a2f01c4bc50182859e6e022802c16af5fc159d89ecc427b5fa44b7f6de375b | `bash experiments/v2_steps/S2/run_all.sh` |
| /mnt/cache/taghavi/saadi_v2/runs/S3 | 6.1 MB | 9b1e2364e1602a17e6afbcc69f2ae6a5a52ae824fd3611cc4c64ca924919b0fb | `bash experiments/v2_steps/S3/run_all.sh` |
| /mnt/cache/taghavi/saadi_v2/states/loogle | 5.0 MB | 3024912b0f72b9ae274a1a9bcff8f3be798e9826e63a64b2bc814255a8b7a756 | `bash experiments/v2_steps/S0/run_all.sh (extract --state loogle)` |
| /mnt/cache/taghavi/saadi_v2/states/musique_32k | 10.4 MB | 8d29a5c5f682b99bcae59a99b09dd3e5bbdd7248a7e91814da0c1a1e3113a84a | `bash experiments/v2_steps/S0/run_all.sh (extract --state musique_32k)` |
| /mnt/cache/taghavi/saadi_v2/states/novelhopqa | 9.8 MB | 1395067438cc4544d8afa72e99aa2cb49e125ea31bbfcc2564670c6941e07f0d | `bash experiments/v2_steps/S0/run_all.sh (extract --state novelhopqa)` |
| /mnt/cache/taghavi/saadi_v2/states/probe_p1b | 3.5 MB | 46e8662b4c917c24360dd7a4a2c78231c14470caa0de4c1a8f0ac9d3c1ead84c | `bash experiments/v2_steps/S0/run_all.sh (extract --state probe_p1b)` |
| /mnt/cache/taghavi/saadi_v2/states/probe_v1 | 3.7 MB | 692fdd24c233e70c884063047a53ba341d774553cc20c7dcd0d3b19521b5422b | `bash experiments/v2_steps/S0/run_all.sh (extract --state probe_v1)` |
| /mnt/cache/taghavi/saadi_v2/states/qasper_64k | 8.5 MB | 309eb0b6715ebe6f9d71db539c2319096774d44edeac08a0863cd9c62a688e1a | `bash experiments/v2_steps/S0/run_all.sh (extract --state qasper_64k)` |
| /mnt/cache/taghavi/saadi_v2/venv | 9.2 GB | f3a30014cc2bbdb63c3ad22fa28a52ce78eabe6cec16aac7b3ded828406f40c8 | `uv venv --python 3.12 $V2_CACHE/venv && VIRTUAL_ENV=$V2_CACHE/venv uv pip install -e '.[repro]' pandas pyarrow scipy gliner==0.2.30` |
