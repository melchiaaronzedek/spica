# Release notes

## 0.1.1

The search package tracks engine snapshot `e03d95087a23634d` from the scaling study. It includes one-scan selection for inner products on GPUs without the Tensor Memory Accelerator and changes to the integer L2 workspace. Packaging adapts imports, library paths and FAISS loading. The implementation retains its internal module name `twinflat`.

The repository adds an offline replay of the saved measurements, an exact scalar reference, CPU tests of the portable search and a figure generator. The selector checks run sequentially, create their output directories and validate the control cases before marking the analysis complete.

The source checkout contains the compatibility libraries, static analysis and experiment summaries. The wheel contains the canonical library and its portable reference. The experiment guide describes which measurements came from earlier builds.
