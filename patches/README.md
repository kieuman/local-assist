# Upstream customization rebase

The integration customizations are maintained in
`custom_components/assist_canonicalizer/`.

`upstream-1.17.0/` contains the exact upstream 1.17.0 versions of the
five integration files that have local customizations. They are the common
ancestor for future updates.

The auto-update workflow uses `tools/rebase_customizations.py` to perform a
three-way merge:

- upstream release: new upstream version
- local customization: current fork integration
- merge base: the pinned upstream 1.17.0 snapshot

Non-overlapping upstream changes and local changes are preserved. If both sides
change the same area incompatibly, the merge fails before writing any output;
the workflow therefore cannot silently replace local customizations.

The manifest keeps the local version suffix (currently `.2`) while following
the upstream release version.

CI runs the same rebase against upstream 1.17.0 and compares the result with
the checked-in integration. This verifies that every current local change is
represented by the rebase process.
