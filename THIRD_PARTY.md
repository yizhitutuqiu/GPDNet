# External resources and scope

The MIT notice in this repository covers the authors' original GPDNet
contributions. It does not grant rights to third-party datasets, external
software, pretrained checkpoints or the paper.

- **Muscles in Action**, Chiquier et al. The ConvTrans architecture, subject
  conditioning convention and split definitions follow the
  [upstream repository at the reference revision](https://github.com/mchiquier/musclesinaction/tree/acd31dd3302b3c64a2cb19b1dc81143dea606fba).
  The local model implements the GPDNet path in PyTorch. For the official
  bare control, [our adapter](docs/official_mia.md) imports the user's own
  checkout at runtime. No root license file was identified at that revision.
  We do not grant or assume MIT permission for that checkout. Obtain code,
  data and weights separately and confirm the terms with their maintainers.
- **Gait120**, Boo et al. Use the [dataset record](https://doi.org/10.6084/m9.figshare.27677016.v1)
  for source files, citation and terms. The preparation script uses the
  separately installed MATLAB reader [mat-io](https://pypi.org/project/mat-io/).
- Runtime dependencies are installed independently. See
  [the dependency list](pyproject.toml) and [preparation instructions](docs/data.md).

Please keep source data, generated lists, caches and checkpoints out of public
commits. This repository contains aggregate and per-fold scores, not participant
recordings.
