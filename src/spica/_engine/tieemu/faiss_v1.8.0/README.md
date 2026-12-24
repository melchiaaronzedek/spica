# FAISS 1.8.0 selection headers (third party, MIT License)

Copied from https://github.com/facebookresearch/faiss at tag `v1.8.0` (`faiss/gpu/utils/`), Copyright (c) Facebook,
Inc. and its affiliates, MIT License (`LICENSE` in this directory). `tieemu.cu` / `tieemu_l2.cu` compile FAISS's own
`BlockSelect` / `blockSelectPair` k-selection from them, so that the tie emulator makes exactly FAISS's comparisons.

- 15 headers are unmodified: `VERBATIM.sha256` lists their SHA-256 digests, equal to those of the v1.8.0 release.
  Check: `cd faiss/gpu/utils && sha256sum -c ../../../VERBATIM.sha256`
- 4 headers are reduced stubs (marked as such in their first lines): `faiss/impl/FaissAssert.h`,
  `faiss/gpu/utils/Tensor.cuh`, `faiss/gpu/utils/Float16.cuh`, `faiss/gpu/utils/ConversionOperators.cuh`. They keep
  only the device-side declarations the selection code needs (host-side resource and thrust code removed).
