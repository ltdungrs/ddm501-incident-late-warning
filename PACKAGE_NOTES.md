# How this public copy differs from the working copy

The experiments ran in a private working repository. This copy was assembled by a script. No measured value, threshold,
label, prediction or interval was changed.

1. **Machine name.** The computer name was recorded in the run files. It is replaced by "Lenovo Legion Y545" in
   79 files, and `SHA256SUMS` in `02_experiments/raw/` and `03_derived/` was regenerated afterwards. The checksums
   here therefore match this copy, not the original files. New runs record the value of the environment variable
   `MACHINE_LABEL`, or "not recorded".
2. **Protocol.** `02_experiments/protocol_lock.md` was locked before any model was trained, with SHA256
   `f4c19225a852b381029e0f378d3ca40239092e151880370fe87390bf0f182a5e`.
   That is the value stored in the run files. In this copy, 14 passages are worded neutrally: they named internal files
   or roles, quoted the approval message, or gave the status before the run. No rule, threshold or count differs. The
   SHA256 of this copy is in `PROTOCOL_SHA256.txt`.
3. **Run log and experiment README.** References to internal review files were removed.
4. **Scripts.** `00_setup.py` no longer looks for an internal approval file, so it prints 23 conditions where the saved
   log shows 24. `common.py` no longer records the computer name. A script that only formatted an internal summary is
   left out. The recounting scripts in `report/checks/` have neutral file names and headers.
5. **Report.** The title page of the public PDF leaves out the student ID, the class, the e-mail address and the lecturer's name,
   and the file has a shorter name. The rest of the report is the same as the submitted one.
6. **Not included.** Article PDFs, the assignment brief and course slides, and internal working notes. Paths such as
   `01_literature/...` in the protocol point to article PDFs that are not redistributed; use the DOIs instead.
