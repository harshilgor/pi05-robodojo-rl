# RoboDojo reuse audit for dual YAM

Source review at [1c175593](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/task/RoboDojo), the revision named in yam_robodojo/install.py. These are candidate mappings by behavior. No Isaac Sim runs were performed. The source checkout lacks the downloaded X5 layouts. The Google Cloud installation remains unverified.

## Task decisions

Each link opens the native implementation. Its scene file is config/<same name>.yml under task/RoboDojo. Compare with [recorded goals](instructions.csv). Every implementation below includes a return-to-origin condition. Keep that as an independent diagnostic and preserve the full native check on unmodified benchmark runs.

| Family | Implementation | Reuse | Change and negative test |
|---|---|---|---|
|03|[pack_objects_into_box](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/task/RoboDojo/tasks/pack_objects_into_box.py)|Four item identities, box and pose checks|Both standard and random instructions face left. Derive signed axes from the goal. A correct left layout must fail a right prompt.|
|05|[hang_mugs](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/task/RoboDojo/tasks/hang_mugs.py)|Rack and handle geometry|Standard and random check three mugs. Spawn white and pink only. Identify supporting pegs by number. Swap the mugs to test failure.|
|13|[cover_blocks](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/task/RoboDojo/tasks/cover_blocks.py)|Cups and staged checks|Replace red/green/blue and fixed spatial order with recorded colors and both prompted permutations. Reject a correct final scene reached in the wrong order.|
|17|[press_by_number](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/task/RoboDojo/tasks/press_by_number.py)|Spring buttons and press/release detection|Native counts come from cards and left goes first. Use prompt counts and order, remove conflicting cards. Reject extra presses and early confirmation.|
|20|[plug_in_charger](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/task/RoboDojo/tasks/plug_in_charger.py)|Depth, containment and upright checks|Native checks reference one socket object. Verify six physical targets and add outlet-specific frames. Fail a fully seated wrong outlet.|
|21|[insert_tubes](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/task/RoboDojo/tasks/insert_tubes.py)|Depth and orientation checks|Three tubes share a slot target. Use two capped tubes and distinct numbered well volumes. Reject the correct depth in a neighboring well.|
|28|[classify_objects](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/task/RoboDojo/tasks/classify_objects.py)|Category grouping and basket checks|Restrict the object pool to writing tools, toy vehicle and camera gear. Accept permutation of whole groups. Fail any mixed bin.|
|34|[play_stacking_toy](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/task/RoboDojo/tasks/play_stacking_toy.py)|Four poles and ten labeled pieces|Verify mesh identities and initialize reference pieces on pegs from footage. Score loose pieces relative to references. Fail a correct shape of the wrong color.|
|35|[align_blocks](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/task/RoboDojo/tasks/align_blocks.py)|Line, contact history and forbidden lift checks|Replace set square with ruler after baseline. Check collision shape and target label. Fail hand-only alignment.|
|39|[classify_objects_by_language](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/task/RoboDojo/tasks/classify_objects_by_language.py)|Assigned basket checks|Constrain assets to figurines, watches and peppers. Match blue/orange/yellow positions. Test all six assignments and reject swapped groups.|

## First pilot

1. Verify the VM revision, asset bundle, YAM registration, camera names and layout link. The installer aliases yam to arx_x5. Inspect reachability and occlusion for both arms on each layout. The local runner only supplies a default instruction for 35.
2. Reproduce 35 with the original set square before changing geometry. Call run_reward after reset. Preserve query history. The runner's keep_going path clears queries, so exclude it from scored tests.
3. Expand the runner's partial alignment and home diagnostics. Native run_reward also requires every cube to contact the tool and move by at least 0.005, plus zero lift events at threshold 0.007. Log these per cube alongside line and home checks. Test aligned but untouched, lifted then replaced, and valid push with arms away. Only the last should pass the proposed manipulation-only objective.
4. Compare unchanged and ruler scenes on matched layouts. Report manipulation success, home, and full rule pass separately. Keep the frozen checkpoint as control. A modified scene is a custom evaluation.
5. Next validate 03 with opposite goals on one layout to prove that language changes scoring. Reuse the same goal record for scene generation, prompt and evaluator across families. Treat native milestone scores as diagnostics until validated for training.

