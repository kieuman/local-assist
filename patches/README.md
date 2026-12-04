# Upstream customization rebase

The integration customizations are maintained in
`custom_components/assist_canonicalizer/`.

`upstream-base/` contains the exact upstream versions of the five integration
files as `.base` fixtures (not Python modules) that have local customizations. This is a **rolling merge base**: after
each successful upstream release, the auto-update workflow advances these
snapshots to the pristine upstream files from that release.

The auto-update workflow uses `tools/rebase_customizations.py` to perform a
three-way merge:

- upstream release: new upstream version
- local customization: current fork integration
- merge base: the last pristine upstream release in `upstream-base/`

Non-overlapping upstream changes and local changes are preserved. If both sides
change the same area incompatibly, the merge fails before writing any output;
the workflow therefore cannot silently replace local customizations.

The manifest keeps the local version suffix (currently `.2`) while following
the upstream release version. The merge base is advanced only after a successful
merge and validation, preventing upstream changes from accumulating as false
local changes across releases.

CI runs the same rebase against the current merge-base release and compares the
result with the checked-in integration. This verifies that every current local
change is represented by the rebase process.
