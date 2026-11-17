# Syncing with PharmaPy-org/PharmaPy

This repository was seeded from the `master` branch of
[PharmaPy-org/PharmaPy](https://github.com/PharmaPy-org/PharmaPy) at commit
7891314, with full history. The shared history is what lets changes move between
the two repositories by merge or cherry-pick, so keep it intact.

## Rules

- Never rewrite published history. Do not force-push `master` or any branch
  someone else has pulled.
- Bring core changes in by merging core `master` on a `sync/YYYY-MM-DD` branch
  and opening a pull request here. Sync at least every two weeks and before each
  milestone.
- Port single commits in either direction with `git cherry-pick -x <sha>`. The
  `-x` records the source commit, so later syncs show what has already moved.
- Keep shared-engine changes and FDA-specific changes in separate commits, so
  engine commits can be ported without the rest.
- Change the shared engine modules (`Connections`, `SimExec`,
  `MultiPhaseVessel`, `Phases*`, `Streams*`) in the core first, then merge them
  in here. New unit-operation modules can start here.
- Label engine work that belongs in the core `upstream:core` and open the core
  pull request against PharmaPy-org/PharmaPy as usual.
- Dependency updates arrive through the core sync. Dependabot does not run in
  this repository.
- Record each sync in issue
  [#39](https://github.com/PharmaPy-FDA/PharmaPy/issues/39): the date, the core
  commit merged, and the commits ported in each direction.

## Local setup

One clone can work with both repositories:

```bash
git remote add fda https://github.com/PharmaPy-FDA/PharmaPy.git
git fetch fda

# Start FDA work from the FDA master branch
git switch -c feat/<topic> fda/master
git push fda feat/<topic>

# Sync: bring core master into FDA
git fetch origin
git switch -c sync/YYYY-MM-DD fda/master
git merge origin/master
git push fda sync/YYYY-MM-DD
```

Always name the remote when pushing. `git push origin ...` publishes to the
public core repository.
