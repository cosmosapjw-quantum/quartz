# C07RF — Rapfi CAL model freeze before full games

After the published TRAIN freeze C06RF, CAL executed 16 episodes, 16 root pairs and 17 actual terminal continuations, with 29,055 NNUE calls. Only one pair changed the recommended move: D=0, F=338, additional root cost=32. All CAL high-probe options lost priced net on average; the learned gate bought 12/16 and scored net -0.08 versus PROBE_LOW. The predeclared selector retained Q64.

RAPFI_MODEL94.json and CAL raw data are now frozen and published before ARENA. The fresh full-game panel will evaluate all six declared arms and keep SELECT=Q64. Training improvement did not transfer to CAL; this is an observed development-selection failure, not a mathematical impossibility claim.

Drift: same NNUE evaluator and B128 opponent, explicit additional physical probe cost, whole-game occupancy reserved for ARENA. Stage backup/push and safe same-cycle duplicate cleanup verified.
