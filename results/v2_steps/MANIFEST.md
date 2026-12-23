# Cache manifest

Large files of the v2 step run stay under /mnt/cache/taghavi/saadi_v2/ (plan, "Environment and storage").
One line each: path, size, checksum (sha256; a directory: sha256 over its sorted per-file sha256 list), and the command that recreates it.

| Path | Size | sha256 | Recreate with |
|---|---|---|---|
| /mnt/cache/taghavi/saadi_v2/S3 | 5.1 MB | 1ed5fb8fcd2bebf1922481b3679b4025e4a6b195fc09e44184b8a363e9ab63cb | `bash experiments/v2_steps/S3/run_all.sh` |
| /mnt/cache/taghavi/saadi_v2/S5 | 11.2 MB | 1bf1d5ea5e1217ff14b8ddd42959b73facf15d276f5d3e6c7eff6a50a1f7d0d0 | `bash experiments/v2_steps/S5/run_check.sh; bash experiments/v2_steps/S5/run_check_v2.sh; bash experiments/v2_steps/S5/run_dev_merge.sh` |
| /mnt/cache/taghavi/saadi_v2/builds/detectiveqa_dev | 13.3 MB | 7728950beed25fae01c287a0c8990da7b6a636a3630b96eb5a9acd77d15e1beb | `bash experiments/v2_steps/T2/run_dqa_dev_build.sh` |
| /mnt/cache/taghavi/saadi_v2/builds/s6_musique_32k_w500_check | 3.0 MB | 58aea836c5aba2f500831d08b7d5f45173f2f75b83603f4b2c154c0ed77cabd6 | `bash experiments/v2_steps/S6/run_all.sh (profile s6_w500)` |
| /mnt/cache/taghavi/saadi_v2/builds/s6_musique_32k_w500_test | 42.2 MB | 025688b9692093d332a3c6c81b761ba5a4a7a06f63041a94d1297234322cc915 | `bash experiments/v2_steps/S6/run_all.sh (profile s6_w500)` |
| /mnt/cache/taghavi/saadi_v2/builds/s6_qasper_64k_w500_check | 4.8 MB | f535aa7d0841d35a4c71d37e39ceb085a636a9aa69953fe8390c3031bd408811 | `bash experiments/v2_steps/S6/run_all.sh (profile s6_w500)` |
| /mnt/cache/taghavi/saadi_v2/builds/s6_qasper_64k_w500_test | 39.1 MB | df4f5cf72df78e96d9f15b2249ae3fd849afc4868845bec9fa04183efa4cb3d5 | `bash experiments/v2_steps/S6/run_all.sh (profile s6_w500)` |
| /mnt/cache/taghavi/saadi_v2/dqa | 72.9 MB | d8097f1a3c45ecadcae1b918f226ef722c8a027ca98ac1c82c97103388864b5b | `bash experiments/v2_steps/T2/run_dqa_dev_build.sh (dqa_prep.py writes it; Phospheneser/DetectiveQA snapshot 001e5c59)` |
| /mnt/cache/taghavi/saadi_v2/runs/S0 | 61.3 MB | 308cb89f35fbbfbdd78a1fe397f9a464eaae47921e9907686731d440249f9564 | `bash experiments/v2_steps/S0/run_all.sh (v1, engine)` |
| /mnt/cache/taghavi/saadi_v2/runs/S1 | 22.5 MB | 42bdc0f7173e1d86fbb9b1ff766b1c15efb49d4bac3a390bf96b0405cb71a3f8 | `bash experiments/v2_steps/S1/run_all.sh` |
| /mnt/cache/taghavi/saadi_v2/runs/S1b | 38.4 MB | 6c0fcadc86a7001a969e50fba8b97ae55474b4b69c3df55238f7b27a63e5c47a | `bash experiments/v2_steps/S1b/run_all.sh` |
| /mnt/cache/taghavi/saadi_v2/runs/S2 | 10.6 MB | 97a2f01c4bc50182859e6e022802c16af5fc159d89ecc427b5fa44b7f6de375b | `bash experiments/v2_steps/S2/run_all.sh` |
| /mnt/cache/taghavi/saadi_v2/runs/S2b | 4.0 MB | 422e409dc520ec158bf16e423710e574f9d76b2d35da99b3c88ec066613938a9 | `python experiments/v2_steps/S2/scripts/s2b.py (test runs of S2b)` |
| /mnt/cache/taghavi/saadi_v2/runs/S3 | 6.1 MB | 9b1e2364e1602a17e6afbcc69f2ae6a5a52ae824fd3611cc4c64ca924919b0fb | `bash experiments/v2_steps/S3/run_all.sh` |
| /mnt/cache/taghavi/saadi_v2/runs/T3 | 3.1 MB | 7d54fde96712887e893c2aeab46f7277b5147924cbc4d403d053c56841dac6e7 | `python experiments/v2_steps/T3/scripts/t3_ghop.py --part test --only s2b,stack_s2b` |
| /mnt/cache/taghavi/saadi_v2/runs/T6 | 3.1 MB | 6030e2e8310d6f6df61c8e70f9f005c08c2868cf762f6c453f2530ce7e30851f | `python experiments/v2_steps/T6/scripts/t6_fusion.py --part test` |
| /mnt/cache/taghavi/saadi_v2/s6 | 14.8 MB | dd9a5bebc219f1867ce4cc1d03a6010ff29a36deaf641be7d956eb3bcced9db5 | `bash experiments/v2_steps/S6/run_all.sh` |
| /mnt/cache/taghavi/saadi_v2/states/dqa_dev | 1.3 MB | 285b457ce01d7819586455abdac7b2f01460a0a6242b35548b0501b553c76dca | `python experiments/v2_steps/T2/scripts/dqa_state.py --part dev` |
| /mnt/cache/taghavi/saadi_v2/states/loogle | 5.0 MB | 3024912b0f72b9ae274a1a9bcff8f3be798e9826e63a64b2bc814255a8b7a756 | `bash experiments/v2_steps/S0/run_all.sh (extract --state loogle)` |
| /mnt/cache/taghavi/saadi_v2/states/musique_32k | 10.4 MB | 8d29a5c5f682b99bcae59a99b09dd3e5bbdd7248a7e91814da0c1a1e3113a84a | `bash experiments/v2_steps/S0/run_all.sh (extract --state musique_32k)` |
| /mnt/cache/taghavi/saadi_v2/states/novelhopqa | 9.8 MB | 1395067438cc4544d8afa72e99aa2cb49e125ea31bbfcc2564670c6941e07f0d | `bash experiments/v2_steps/S0/run_all.sh (extract --state novelhopqa)` |
| /mnt/cache/taghavi/saadi_v2/states/probe_p1b | 3.5 MB | 46e8662b4c917c24360dd7a4a2c78231c14470caa0de4c1a8f0ac9d3c1ead84c | `bash experiments/v2_steps/S0/run_all.sh (extract --state probe_p1b)` |
| /mnt/cache/taghavi/saadi_v2/states/probe_v1 | 3.7 MB | 692fdd24c233e70c884063047a53ba341d774553cc20c7dcd0d3b19521b5422b | `bash experiments/v2_steps/S0/run_all.sh (extract --state probe_v1)` |
| /mnt/cache/taghavi/saadi_v2/states/qasper_64k | 8.5 MB | 309eb0b6715ebe6f9d71db539c2319096774d44edeac08a0863cd9c62a688e1a | `bash experiments/v2_steps/S0/run_all.sh (extract --state qasper_64k)` |
| /mnt/cache/taghavi/saadi_v2/venv | 9.2 GB | f3a30014cc2bbdb63c3ad22fa28a52ce78eabe6cec16aac7b3ded828406f40c8 | `uv venv --python 3.12 $V2_CACHE/venv && VIRTUAL_ENV=$V2_CACHE/venv uv pip install -e '.[repro]' pandas pyarrow scipy gliner==0.2.30` |
| /mnt/cache/taghavi/saadi_v2/S7 | 21.1 MB | e2973c47a2e0bb15c52a4eb612ec44f25101a2416d22465c21a1a417cba00af3 | `bash experiments/v2_steps/S7/run_all.sh dev && bash experiments/v2_steps/S7/run_rest.sh` |
| /mnt/cache/taghavi/saadi_v2/runs/S7 | 1.0 MB | c3c50eb0d9041b0e277b2a0cc6cc96bcbcf7d958056d15522528871981ff3e34 | `python experiments/v2_steps/S7/scripts/s7_runs.py` |
| /mnt/cache/taghavi/saadi_v2/runs/S6 | 4.8 MB | 1bcae4981191672797121a08fd6ca19d0b4c419cd50616bd017babe047c87bfa | `python experiments/v2_steps/S6/scripts/s6_score.py --part test [--variant s6u]` |
| /mnt/cache/taghavi/saadi_v2/states/s6_musique_32k | 3.6 MB | b785fb18fc39bfcd842b086400084629d86dae35edc5cf0934245c9c63609146 | `python experiments/v2_steps/S6/scripts/s6_map.py --part test` |
| /mnt/cache/taghavi/saadi_v2/states/s6_musique_32k_check | 0.2 MB | a73b9408b4008eb0a61e10713fb47494cf8b82fc685790d199e51dad493a3cf9 | `python experiments/v2_steps/S6/scripts/s6_map.py --part check` |
| /mnt/cache/taghavi/saadi_v2/states/s6_qasper_64k | 2.9 MB | 2ba0e5f4ca191851187d31954fede24490a03bb706031f2ae5afe173c9aca5a0 | `python experiments/v2_steps/S6/scripts/s6_map.py --part test` |
| /mnt/cache/taghavi/saadi_v2/states/s6_qasper_64k_check | 0.4 MB | 31ac8d84995a41d3a5d35cff47852d50717c5b92247d3b35201e60f442a2df48 | `python experiments/v2_steps/S6/scripts/s6_map.py --part check` |
| /mnt/cache/taghavi/saadi_v2/states/s6u_musique_32k | 4.3 MB | 7eb91a095a85c3887bc73781184d972022e7013296830c97dfc9e172ca33c3d0 | `python experiments/v2_steps/S6/scripts/s6_map.py --part test --reparse 1000` |
| /mnt/cache/taghavi/saadi_v2/states/s6u_musique_32k_check | 0.3 MB | d6049affc04d5ce184a6d89612b89c7b9500a89ba807002e7fd9d177a863da90 | `python experiments/v2_steps/S6/scripts/s6_map.py --part check --reparse 1000` |
| /mnt/cache/taghavi/saadi_v2/states/s6u_qasper_64k | 3.2 MB | 3594922bd8d2a3262dea6d21081fac78f13582b57d54b4e8ac4567f4f8e0a6e0 | `python experiments/v2_steps/S6/scripts/s6_map.py --part test --reparse 1000` |
| /mnt/cache/taghavi/saadi_v2/states/s6u_qasper_64k_check | 0.4 MB | 22061d008f5506d2c1d3428d2f10ecedbf8d72bc51f8d76887cac2ce694c9d68 | `python experiments/v2_steps/S6/scripts/s6_map.py --part check --reparse 1000` |
| /mnt/cache/taghavi/saadi_v2/states/v1u_musique_32k | 11.5 MB | 087b243cdf54d6479933f2ba9f1c609a5b4a9ffacc0f8491a04447cfed8d6b39 | `python experiments/v2_steps/V1u/scripts/v1u.py extract --ds musique_32k` |
| /mnt/cache/taghavi/saadi_v2/states/v1u_qasper_64k | 9.2 MB | 3f30d5b5e4300e65387c03e1c076f04054dd72caecd695fe53de690cc92ca9f4 | `python experiments/v2_steps/V1u/scripts/v1u.py extract --ds qasper_64k` |
| /mnt/cache/taghavi/saadi_v2/states/v1u_novelhopqa | 10.6 MB | 9692dd0513ad71cc36be84cb282da8dbde09fb4a2beac1629b1da10e4954a304 | `python experiments/v2_steps/V1u/scripts/v1u.py extract --ds novelhopqa` |
| /mnt/cache/taghavi/saadi_v2/states/v1u_loogle | 6.5 MB | 9b334d6c0ad0b6a4bdf4400d287b90ada54e7a0a5102fa424dee8bea026ece97 | `python experiments/v2_steps/V1u/scripts/v1u.py extract --ds loogle` |
| /mnt/cache/taghavi/saadi_v2/runs/V1u | 3.3 MB | 4436f2a164da1d44124d6725ab0f1c84963b2cda13c3cc6a98cf52892734e307 | `python experiments/v2_steps/V1u/scripts/v1u_score.py --part test` |
