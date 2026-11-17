# PharmaPy: FDA project

This repository holds the PharmaPy work for the FDA project *Risk-based digital
design and operation of sustainable end-to-end optimal modular pharmaceutical
manufacturing systems* (FDABAA-26-00123, Purdue University). The period of
performance is 2026-10-01 to 2028-09-30.

It shares its Git history with the core library,
[PharmaPy-org/PharmaPy](https://github.com/PharmaPy-org/PharmaPy). New unit
operations and capabilities built here are meant to return to the core; see
[SYNC.md](SYNC.md).

## Objectives

Each proposal aim has a milestone and a tracker issue:

| Aim | Tracker |
|---|---|
| 1. Open-source pharmaceutical digital twin library (PDTL) | [#33](https://github.com/PharmaPy-FDA/PharmaPy/issues/33) |
| 2. Digital design and analysis | [#34](https://github.com/PharmaPy-FDA/PharmaPy/issues/34) |
| 3. Industry 4.0 process operations management | [#35](https://github.com/PharmaPy-FDA/PharmaPy/issues/35) |
| 4. Modular manufacturing system testbeds | [#36](https://github.com/PharmaPy-FDA/PharmaPy/issues/36) |
| 5. Case studies: Aripiprazole and ADC | [#37](https://github.com/PharmaPy-FDA/PharmaPy/issues/37) |
| 6. Knowledge transfer and workforce development | [#38](https://github.com/PharmaPy-FDA/PharmaPy/issues/38) |

Each task in the Statement of Work has its own
[milestone](https://github.com/PharmaPy-FDA/PharmaPy/milestones), due at the end
of its deliverable's quarter, and one deliverable issue (#1 to #32). Quarters
count from the start date: Q1 ends 2026-12-31 and Q8 ends 2028-09-30.

Labels:

- `aim:N` and `deliverable:DN` link work to the proposal.
- `type:software`, `type:hardware`, `type:experimental` and `type:training`
  separate PharmaPy code from testbed, laboratory and training work.
- `gantt-milestone` and `workshop` mark the dates shown in the proposal's
  project timeline.
- `upstream:core` marks engine changes to port to PharmaPy-org/PharmaPy.

## Contributing

[AGENTS.md](AGENTS.md), [CONTRIBUTING.md](CONTRIBUTING.md) and
[TESTING.md](TESTING.md) apply here unchanged. Link every pull request to the
deliverable issue it serves.

Do not commit proposal documents, budgets or unpublished experimental data
without the PI's approval. Publications and presentations from this project are
coordinated with the FDA before public release.
