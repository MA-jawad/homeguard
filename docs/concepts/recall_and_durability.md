# Recall without home clips, fresh held-out days, power cuts (2026-11-08)

## What it does
- **Recall suite** (`scripts/recall_suite.py`): plays known events through the shipped rules. Synthetic stick figures
  test logic and timing; real MEVA dev skeletons, edited into falls/climbs/thefts, test the rules on real pose noise;
  public fall videos (GMDCSA-24, CAUCAFall) test the whole chain. The three are never added together.
- **Fresh held-out days**: four MEVA days chosen from file names only, committed before download, run once with the
  frozen system.
- **Power-cut simulation** (`scripts/power_cut_sim.py`): strace records every write/fsync/rename; the disk is rebuilt
  as a power cut could leave it, and the system restarted on it.

## Alternatives
- Wait for staged home clips (best, but not available yet); NTU RGB+D skeletons (needs an agreement); a real power cut
  (needs a machine we may switch off, or root for dm-flakey-style tools).

## Why this choice
A rule that never fires on normal footage may simply be inert; the suite showed that the fall rule was. Real video is
kept for evidence only, never for design, so its numbers stay honest.

## Failure cases
Synthetic success says nothing about the detector or pose model; semi-synthetic crouch rests on ONE real squat; falls
along the camera axis are missed; the power-cut model ignores torn sectors and lying disks.

## 10 interview Q&As
1. *What did the recall suite find?* The fall rule could never fire (true ~1 s, waited 2 s); zones drawn to the frame
   edge missed people cut by it; climbing needed a visible nose; a hidden parked bike counted as stolen.
2. *Why three kinds of evidence?* Each tests a different layer: logic, pose noise, the full chain. Mixing them would
   let easy synthetic cases inflate the real number.
3. *Why is real fall recall only 0.14-0.36?* Falls toward or away from a high camera keep the box tall; short clips end
   before the 2 s confirmation. The head-drop condition also costs recall but removes false alarms (held-out ablation).
4. *Why not change the rule after seeing the ablation?* The real clips would then be tuning data, not evidence.
5. *How was the fresh set kept clean?* Selection rule in code, run on S3 names only, committed before download;
   system frozen in an earlier commit; one run; results reported as they came.
6. *The first fresh run crashed; isn't the rerun a second look?* It crashed from my script deleting model files, not
   from results; nothing was changed; the models were verified identical before the identical rerun. Disclosed.
7. *Why does a hidden bike now not count as gone?* Only time with the parked spot in plain view counts; a thief who
   takes it leaves the spot empty, so the alert still comes, a little later.
8. *Why tile the seat scan instead of a bigger input?* Same gain on dev, but exported engines have a fixed input size.
9. *What survives a power cut?* The database (WAL + fsync); most clips do not, because renames are not made durable.
10. *Why can't you just drop the page cache?* It needs root, and drop_caches only frees clean pages; unwritten data
    would still be written, so it would not simulate a cut at all.
