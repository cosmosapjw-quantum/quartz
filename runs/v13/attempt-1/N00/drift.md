# N00 Drift Audit

- Original goal (`15f3a1986` README / `7241ad0c` THESIS P1–P4): reduce decision risk per unit compute via game-agnostic mathematical controller with observer-only CPU networks.
- N00 scope: zero algorithmic or game code changes; baseline verification & clean v1.2 restore only.
- Isolated venv created on extdrive (`quartz.__file__` verified inside v1.3 worktree, eliminating Dropbox leak).
- `src/games` tree matches frozen `aa2e1332ad672907ab765244f3516be2a561b5a1` (`36d090d84773438951f7cb7b832c2a0d17d426d8`).
- Provenance skeleton zip/patch intact and hashed.
- Debian backup host unavailable in SSH/Tailscale; external backup verified on `/mnt/extdrive/QuartzResearch/quartz_v13_20261220/backups`.
- Verdict: PASS (baseline intact, v1.2 clean restore + dual-model GPU smoke verified).
