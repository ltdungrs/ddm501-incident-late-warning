# Third-party data and software

No third-party data file is stored in this repository. `02_experiments/scripts/00_setup.py` downloads both sources and
checks their SHA256.

## UCI 498: Incident management process enriched event log

- Creators: C. Amaral, M. Fantinato, S. Peres (2018), UCI Machine Learning Repository, https://doi.org/10.24432/C57S4H
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- Changes made here: incidents were filtered, labels were computed, features were rebuilt at four hours after opening,
  and models were scored. The files `02_experiments/raw/F_*`, `S_*` and `R_*` and the tables in `03_derived/` contain
  incident numbers, labels and predictions derived from this log. The creators do not endorse this work.

## Package of Mishra et al. 2026

- Zenodo record 17745286, file `lnm8910/build-prediction-ci-cd-app-1.0.4.zip`, accompanying the article
  https://doi.org/10.1371/journal.pone.0340167
- Use here: one CSV file is read. No code from the package is run or copied. The files `02_experiments/raw/M_*` contain
  build numbers, labels and predictions derived from that CSV.
- Licence of the package:

```
MIT License

Copyright (c) 2025 Amit Rangari, Lalit Narayan Mishra, Sandesh Nagrare, Saroj Kumar Nayak

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
